use super::*;
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use tower::ServiceExt;

pub fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: "hi".into(),
        reasoning_content: None,
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }]
}

/// Router backed by a headless state — no Engine, so /health and /v1/models work
/// but /v1/chat/completions would return 500.  That's fine: we never call it here.
pub fn test_router() -> Router {
    build_router(AppState::headless(
        "test-model",
        Arc::new(Config::default()),
    ))
}

// --- HTTP endpoint tests (no Engine required) ---------------------------

#[tokio::test]
async fn health_returns_200() {
    let resp = test_router()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

/// Poll until `done`, panicking with `what` after ten seconds.
pub async fn wait_for(what: &str, mut done: impl FnMut() -> bool) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !done() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Where a [`HeldGen`] holds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HeldAt {
    /// In [`held_model`]'s loader.
    Load,
    Preparation,
    Generation,
}

/// A model whose load holds at [`HeldAt::Load`] and then succeeds, or fails.
pub fn held_model(held: &Arc<HeldGen>, fails: bool) -> ManagedModel {
    let held = held.clone();
    ManagedModel::declared(
        "m",
        1,
        ModelPolicy::default(),
        Arc::new(move || {
            held.hold(HeldAt::Load);
            anyhow::ensure!(!fails, "no such weights");
            Ok(LoadedModel::new(held.clone()))
        }),
    )
}

/// A generator whose preparation or generation does not return until released, whatever `cancel`
/// says: work that goes on after its client left.
pub struct HeldGen {
    at: HeldAt,
    entered: AtomicBool,
    released: AtomicBool,
}

impl HeldGen {
    pub fn new(at: HeldAt) -> Arc<Self> {
        Arc::new(Self {
            at,
            entered: AtomicBool::new(false),
            released: AtomicBool::new(false),
        })
    }

    /// Resolve once the held step has started.
    pub async fn entered(&self) {
        wait_for("the held step to start", || {
            self.entered.load(Ordering::SeqCst)
        })
        .await;
    }

    pub fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
    }

    /// Bounded, so a failed test does not hang on the runtime waiting for this thread.
    fn hold(&self, at: HeldAt) {
        if self.at != at {
            return;
        }
        self.entered.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !self.released.load(Ordering::SeqCst) {
            assert!(std::time::Instant::now() < deadline, "never released");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

impl ChatGenerator for HeldGen {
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
        self.hold(HeldAt::Preparation);
        Ok(None)
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.hold(HeldAt::Generation);
        Ok(ChatOutcome::default())
    }
}

/// A listener a caller bound itself is still blocking, which tokio does not take as it is.
#[tokio::test]
async fn a_blocking_listener_passed_in_is_served() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut server = tokio::spawn(serve_activated_state(
        AppState::headless("m", Arc::new(Config::default())),
        infr_plat::socket::ActivatedListener::Tcp(listener),
    ));
    let probe = async {
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await?;
        stream
            .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await?;
        let mut reply = String::new();
        stream.read_to_string(&mut reply).await?;
        std::io::Result::Ok(reply)
    };
    let reply = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::select! {
            ended = &mut server => panic!("the server ended: {ended:?}"),
            reply = probe => reply.unwrap(),
        }
    })
    .await
    .expect("no reply");
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    server.abort();
}

/// A generator whose backend the test poisons.
struct PoisonableGen(Arc<AtomicBool>);
impl ChatGenerator for PoisonableGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn poisoned(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::bail!("poisoned")
    }
}

#[tokio::test]
async fn health_turns_503_with_no_body_once_any_hosted_backend_is_poisoned() {
    let flag = Arc::new(AtomicBool::new(false));
    let ok: Arc<dyn ChatGenerator> = Arc::new(EchoGen("ok"));
    let sick: Arc<dyn ChatGenerator> = Arc::new(PoisonableGen(flag.clone()));
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    let router = build_router(AppState::multi(
        vec![("ok".into(), ok, 1), ("sick".into(), sick, 1)],
        Arc::new(cfg),
    ));
    let probe = |router: Router| async move {
        let resp = router
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        (status, body)
    };
    let (status, body) = probe(router.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.is_empty());

    flag.store(true, Ordering::SeqCst);
    let (status, body) = probe(router).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.is_empty());
}

#[tokio::test]
async fn models_returns_200_with_expected_shape() {
    let resp = test_router()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();

    assert_eq!(json["object"], "list");
    let card = &json["data"][0];
    assert_eq!(card["id"], "test-model");
    assert_eq!(card["object"], "model");
    assert_eq!(card["owned_by"], "local");
}

/// The vocabulary every test generator reports, for the `logit_bias` id check.
pub const TEST_VOCAB: usize = 1000;

/// What a test generator with nothing to say about its device reports.
pub fn cpu_status() -> GeneratorStatus {
    GeneratorStatus {
        backend: "cpu",
        device: None,
        ctx_per_slot: None,
        memory: None,
    }
}

/// A stub generator that streams back exactly one content delta naming the model it belongs to,
/// so a routing test can prove WHICH generator answered.
pub struct EchoGen(pub(crate) &'static str);
impl ChatGenerator for EchoGen {
    fn status(&self) -> GeneratorStatus {
        GeneratorStatus {
            backend: "vulkan",
            device: Some(format!("dev-{}", self.0)),
            ctx_per_slot: Some(4096),
            memory: Some(DeviceMemory {
                total_bytes: 8 << 30,
                available_bytes: 6 << 30,
                device_total_bytes: 8 << 30,
                limit_bytes: None,
                live: true,
                unified: false,
            }),
        }
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content(format!("from:{}", self.0)));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// The log probability of the token `hi`, with one alternative when `top_logprobs` asks.
pub fn hi_logprob(top_logprobs: usize) -> infr_chat::TokenLogprob {
    let mut top = vec![infr_chat::TokenLogprobAlt {
        token: 9,
        text: "ho".into(),
        bytes: b"ho".to_vec(),
        logprob: -1.5,
    }];
    top.truncate(top_logprobs);
    infr_chat::TokenLogprob {
        token: 7,
        text: "hi".into(),
        bytes: b"hi".to_vec(),
        logprob: -0.25,
        top,
    }
}

/// A generator that reports one token's log probability and then its text.
pub struct LogprobGen;
impl ChatGenerator for LogprobGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        assert!(params.logprobs, "the server only asks when requested");
        on_delta(Delta::Logprob(hi_logprob(params.top_logprobs)));
        on_delta(Delta::Content("hi".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

pub fn multi_router() -> Router {
    let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("beta"));
    build_router(AppState::multi(
        vec![("alpha".into(), a, 2), ("beta".into(), b, 2)],
        Arc::new(Config::default()),
    ))
}

#[tokio::test]
async fn multi_models_are_all_listed() {
    let resp = multi_router()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let ids: Vec<&str> = json["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["alpha", "beta"]);
}

/// A request naming `beta` must be answered by beta's generator; an unknown name falls to the
/// default (first-listed `alpha`). This is the whole multi-model routing contract.
async fn chat_model_field(router: Router, requested: &str) -> (String, String) {
    let body =
        format!(r#"{{"model":"{requested}","messages":[{{"role":"user","content":"hi"}}]}}"#);
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    (
        json["model"].as_str().unwrap().to_string(),
        json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_string(),
    )
}

#[tokio::test]
async fn request_routes_to_named_model() {
    let (model, content) = chat_model_field(multi_router(), "beta").await;
    assert_eq!(model, "beta");
    assert_eq!(content, "from:beta");
}

#[tokio::test]
async fn unknown_model_falls_to_default() {
    let (model, content) = chat_model_field(multi_router(), "does-not-exist").await;
    assert_eq!(model, "alpha");
    assert_eq!(content, "from:alpha");
}

// --- a chat request parsed from JSON ------------------------------------

pub fn req(raw: &str) -> ChatRequest {
    serde_json::from_str(raw).unwrap()
}

// --- finish_reason ------------------------------------------------------

#[test]
fn finish_reason_strings() {
    assert_eq!(Finish::Stop.as_str(), "stop");
    assert_eq!(Finish::Length.as_str(), "length");
    assert_eq!(Finish::ToolCalls.as_str(), "tool_calls");
}

// --- max_tokens clamp --------------------------------

#[test]
fn max_tokens_clamps_absurd_values_but_passes_unset_and_normal() {
    // Unset stays unset — the generator keeps applying its own INFR_MAX_NEW default (behaviour
    // unchanged for requests that don't ask for a budget).
    assert_eq!(clamp_max_tokens(None, 1000), None);
    // A sane value under the cap is untouched.
    assert_eq!(clamp_max_tokens(Some(512), 1000), Some(512));
    // An absurd value is capped, not rejected.
    assert_eq!(clamp_max_tokens(Some(10_000_000), 1000), Some(1000));
    // Exactly the cap passes.
    assert_eq!(clamp_max_tokens(Some(1000), 1000), Some(1000));
}

// --- optional bearer auth ----------------------------

/// Whether a request carrying `auth_header` passes the gate of a server configured with `keys`.
fn authorize(keys: &[&str], auth_header: Option<&str>) -> bool {
    keys.is_empty() || matching_key(keys, auth_header).is_some()
}

#[test]
fn auth_disabled_allows_everything() {
    // No key configured => open, regardless of what the client sends.
    assert!(authorize(&[], None));
    assert!(authorize(&[], Some("Bearer whatever")));
    assert!(authorize(&[], Some("garbage")));
}

#[test]
fn auth_enabled_requires_matching_bearer() {
    let key = &["s3cret"];
    // RFC 9110 §11.1: auth schemes are case-insensitive.
    assert!(authorize(key, Some("Bearer s3cret")));
    assert!(authorize(key, Some("bearer s3cret")));
    assert!(authorize(key, Some("BEARER s3cret")));
    assert!(authorize(key, Some("BeArEr s3cret")));
    assert_eq!(matching_key(key, Some("BEARER s3cret")), Some(0));
    assert_eq!(matching_key(key, Some("BeArEr s3cret")), Some(0));
    // Wrong token, missing header, or malformed scheme => denied.
    assert!(!authorize(key, Some("Bearer wrong")));
    assert!(!authorize(key, None));
    assert!(!authorize(key, Some("s3cret")));
    assert!(!authorize(key, Some("Basic s3cret")));
    assert_eq!(matching_key(key, Some("Basic s3cret")), None);
}

/// Every listed key is accepted, none of them is mistaken for another, and a token that is
/// none of them is refused. The answer is the matching key's position, which names its tenant.
#[test]
fn auth_accepts_each_listed_key_and_reports_which() {
    let keys = &["alpha", "beta", "gamma"];
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(matching_key(keys, Some(&format!("Bearer {k}"))), Some(i));
    }
    assert_eq!(matching_key(keys, Some("Bearer delta")), None);
    assert_eq!(matching_key(keys, Some("Bearer alph")), None);
    assert_eq!(matching_key(keys, Some("Bearer ")), None);
    assert_eq!(matching_key(keys, None), None);
    // The same key listed twice is one client: its first position.
    assert_eq!(matching_key(&["a", "b", "a"], Some("Bearer a")), Some(0));
}

/// The constant-time swap is a comparison, not a hash or a prefix check — so pin the two
/// mistakes a hand-rolled "no early exit" loop typically makes.
///
/// 1. SAME-LENGTH tokens must still be decided on CONTENT. A fold that ORs XORs together is
///    easy to get wrong in the direction of always-equal (e.g. accumulating `&=`, or seeding
///    the accumulator with the wrong identity), and same-length pairs are the only case where
///    that bug is invisible to the length check.
/// 2. A correct PREFIX must be rejected. `ct_eq` answers `false` on a length mismatch, but a
///    zip-based loop silently compares only `min(len)` bytes and would accept `"s3c"` for
///    `"s3cret"` — the exact shape an attacker walks a key out with.
#[test]
fn auth_compares_full_token_not_a_prefix() {
    let key = &["s3cret"];
    // Same length as the wrong token below, and correct => allowed.
    assert!(authorize(key, Some("Bearer s3cret")));
    // Same length, differs only in the LAST byte => denied.
    assert!(!authorize(key, Some("Bearer s3creT")));
    // Same length, differs only in the FIRST byte => denied.
    assert!(!authorize(key, Some("Bearer S3cret")));
    // Correct prefix, short => denied (never "equal so far, therefore equal").
    assert!(!authorize(key, Some("Bearer s3c")));
    assert!(!authorize(key, Some("Bearer s")));
    assert!(!authorize(key, Some("Bearer ")));
    // Correct prefix, long => denied.
    assert!(!authorize(key, Some("Bearer s3cretx")));
    // The header's `str::trim` still runs before the compare (surrounding whitespace is not
    // part of the token), so a padded correct token is accepted and a padded wrong one is not.
    assert!(authorize(key, Some("Bearer   s3cret  ")));
    assert!(!authorize(key, Some("Bearer   s3cre  ")));
}

// --- the `serve.*` knobs, driven through a `Config` (never the environment) ------

/// `serve.api_keys` decides whether auth is on, and empty entries still mean OFF — the grammar
/// `INFR_API_KEYS=` has. Getting this backwards would turn an empty key into a credential every
/// request has to guess, so it is asserted explicitly.
#[test]
fn configured_api_keys_read_the_config_and_empty_still_means_no_auth() {
    let mut cfg = Config::default();
    assert!(
        configured_api_keys(&cfg).is_empty(),
        "unset => auth disabled"
    );

    cfg.serve.api_keys = Some(vec![]);
    assert!(
        configured_api_keys(&cfg).is_empty(),
        "empty list => auth DISABLED"
    );

    cfg.serve.api_keys = Some(vec![String::new()]);
    assert!(
        configured_api_keys(&cfg).is_empty(),
        "empty key => auth DISABLED"
    );

    cfg.serve.api_keys = Some(vec!["hunter2".into(), String::new(), "swordfish".into()]);
    assert_eq!(configured_api_keys(&cfg), ["hunter2", "swordfish"]);
    // …and a configured key really does gate the request, and an empty token matches none.
    let keys = configured_api_keys(&cfg);
    assert!(authorize(&keys, Some("Bearer hunter2")));
    assert!(authorize(&keys, Some("Bearer swordfish")));
    assert!(!authorize(&keys, None));
    assert!(!authorize(&keys, Some("Bearer ")));
}

/// `serve.max_reply_tokens` feeds the clamp, and a non-positive value falls back to the shipped
/// default rather than clamping every request to zero.
#[test]
fn serve_max_reply_tokens_reads_the_config_and_rejects_non_positive() {
    let mut cfg = Config::default();
    assert_eq!(max_reply_tokens(&cfg), DEFAULT_MAX_REPLY_TOKENS);

    cfg.serve.max_reply_tokens = 4096;
    assert_eq!(max_reply_tokens(&cfg), 4096);
    assert_eq!(
        clamp_max_tokens(Some(10_000), max_reply_tokens(&cfg)),
        Some(4096)
    );

    cfg.serve.max_reply_tokens = 0;
    assert_eq!(max_reply_tokens(&cfg), DEFAULT_MAX_REPLY_TOKENS);
}

/// The launch overlays mirror [`max_reply_tokens`]'s `> 0` grammar by mapping a zero budget to
/// `serve.max_reply_tokens`'s own default, so the fallback for `0` must be that same number:
/// changing either alone turns this red.
#[test]
fn a_zero_reply_budget_falls_back_to_the_fields_own_default() {
    let mut cfg = Config::default();
    cfg.serve.max_reply_tokens = 0;
    assert_eq!(
        max_reply_tokens(&cfg),
        Config::default().serve.max_reply_tokens
    );
    assert_eq!(max_reply_tokens(&cfg), 131_072);
}

/// End to end through the router: a state built with `serve.api_keys` set answers 401 without a
/// bearer token and gets past auth with one. Proves the handler reads the state's config, not
/// the process environment.
#[tokio::test]
async fn configured_api_keys_gate_the_chat_endpoint() {
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    let state = AppState::headless("test-model", Arc::new(cfg));
    let body = r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#;
    let req = |auth: Option<&str>| {
        let mut b = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json");
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::from(body)).unwrap()
    };
    let resp = build_router(state.clone())
        .oneshot(req(None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    // With the right token the request gets PAST auth (headless => 500 from the missing
    // engine, which is exactly "not 401").
    let resp = build_router(state)
        .oneshot(req(Some("Bearer s3cret")))
        .await
        .unwrap();
    assert_ne!(resp.status(), StatusCode::UNAUTHORIZED);
}

/// `/v1/models` enumerates what the process is hosting, so a configured key must gate it too —
/// otherwise anyone who can reach the port learns every model id for free, on a server whose
/// operator explicitly said it is not open. `/health` must stay OPEN through the same config: a
/// load balancer holds no bearer token, and a bare 200 discloses nothing.
#[tokio::test]
async fn configured_api_keys_gate_models_but_never_health() {
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    let state = AppState::headless("test-model", Arc::new(cfg));
    let get = |uri: &str, auth: Option<&str>| {
        let mut b = Request::builder().uri(uri);
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::empty()).unwrap()
    };

    // No bearer => 401, in the same envelope the chat handler returns.
    let resp = build_router(state.clone())
        .oneshot(get("/v1/models", None))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "invalid_api_key");
    assert_eq!(
        v["error"]["message"],
        "missing or invalid Authorization bearer token"
    );
    // …and the model list did NOT leak into the error body.
    assert!(
        !String::from_utf8_lossy(&bytes).contains("test-model"),
        "a 401 must not disclose the model set: {bytes:?}"
    );

    // Wrong bearer => still 401.
    let resp = build_router(state.clone())
        .oneshot(get("/v1/models", Some("Bearer wrong")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // Right bearer => the unchanged 200 body.
    let resp = build_router(state.clone())
        .oneshot(get("/v1/models", Some("Bearer s3cret")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "test-model");
    assert_eq!(v["data"][0]["object"], "model");
    assert_eq!(v["data"][0]["owned_by"], "local");

    // /health is open both ways.
    for auth in [None, Some("Bearer s3cret")] {
        let resp = build_router(state.clone())
            .oneshot(get("/health", auth))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "auth={auth:?}");
    }
}

// --- per-request wall-clock deadline ------------------------------------

/// `serve.request_timeout_secs` is OFF (unbounded) by default, and `0` explicitly means the
/// same thing — a deadline truncates legitimate long replies, so it is opt-in only.
#[test]
fn request_timeout_is_off_by_default_and_zero_means_unbounded() {
    let mut cfg = Config::default();
    assert_eq!(request_timeout(&cfg), None, "default => no deadline");

    cfg.serve.request_timeout_secs = 0;
    assert_eq!(request_timeout(&cfg), None, "0 => no deadline");

    cfg.serve.request_timeout_secs = 300;
    assert_eq!(request_timeout(&cfg), Some(Duration::from_secs(300)));

    // An absurd duration that overflows `Instant::checked_add` must not panic; treat as unbounded.
    assert!(RequestDeadline::arm(Duration::from_secs(u64::MAX)).is_none());
}

#[test]
fn queue_timeout_defaults_to_none_and_check_serve_config_validates_models() {
    let loopback: SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let mut cfg = Config::default();
    assert_eq!(queue_timeout(&cfg), None);
    cfg.serve.queue_timeout_secs = 12;
    assert_eq!(queue_timeout(&cfg), Some(Duration::from_secs(12)));

    cfg.serve.max_resident = Some(0);
    let err = check_serve_config(&cfg, loopback).unwrap_err();
    assert!(err.to_string().contains("max_resident"), "{err}");
    cfg.serve.max_resident = Some(2);

    cfg.serve.models.insert(
        "coder",
        infr_core::config::ServeModelCfg {
            path: "coder.gguf".into(),
            ..Default::default()
        },
    );
    assert!(check_serve_config(&cfg, loopback).is_ok());

    cfg.multi.tensor_parallel = Some(vec![0, 1]);
    let err = check_serve_config(&cfg, loopback).unwrap_err();
    assert!(err.to_string().contains("coder"), "{err}");
}

/// One entry hosting `gen`, routed as `"m"` — the handler-level fixture the deadline tests
/// need, since `non_streaming`/`streaming` take a `ModelEntry` and a deadline directly (the
/// knob is in whole SECONDS, so driving these through the router could not stay sub-second).
pub fn deadline_entry(generator: Arc<dyn ChatGenerator>) -> ModelEntry {
    AppState::new(generator, "m", 1, Arc::new(Config::default())).route("m")
}

/// The count of a request a test builds itself.
pub fn test_count(id: u64, stats: Arc<ServeStats>) -> Arc<RequestCount> {
    RequestCount::new(id, "/v1/chat/completions", "m".into(), stats)
}

/// The per-request context the two generation paths take, with a fresh (undrained) stats sink —
/// the handler builds this from the request; a test that calls `streaming`/`non_streaming`
/// directly has to build its own.
pub fn test_ctx(deadline: Option<Duration>, stream: bool) -> ReqCtx {
    let id = next_req_id();
    ReqCtx {
        id,
        cid: "cid".into(),
        model_id: "m".into(),
        created: 0,
        deadline: deadline.and_then(RequestDeadline::arm),
        queue_deadline: None,
        keep_alive: None,
        stream,
        include_usage: false,
        count: test_count(id, Arc::default()),
        activity: None,
    }
}

pub async fn body_json(resp: Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

// --- a generator that fails, and slot occupancy -------------------------

/// A generator whose `chat` fails mid-stream. The streaming path must NOT relabel this as a
/// clean `stop`; it must emit a terminal error frame, then `[DONE]`.
pub struct FailGen;
impl ChatGenerator for FailGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        anyhow::bail!("boom mid-stream")
    }
}

/// KV slot occupancy is `busy/total` across every hosted model — the number the periodic line
/// reports. It has to count HELD permits, not available ones.
#[tokio::test]
async fn slot_occupancy_counts_held_permits_across_models() {
    let a: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    let b: Arc<dyn ChatGenerator> = Arc::new(EchoGen("beta"));
    let state = AppState::multi(
        vec![("alpha".into(), a, 3), ("beta".into(), b, 1)],
        Arc::new(Config::default()),
    );
    assert_eq!(state.slot_occupancy(), (0, 4));
    let held = state.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    assert_eq!(state.slot_occupancy(), (1, 4));
    let held2 = state.manager.models()[1]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    assert_eq!(state.slot_occupancy(), (2, 4));
    drop(held);
    drop(held2);
    assert_eq!(state.slot_occupancy(), (0, 4));
}

// --- wire contract: usage, context length, body rejections, hang-ups ----

/// POST `body` to the chat route of `router` with a JSON content type.
pub async fn post_chat(router: Router, body: &str) -> Response {
    router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap()
}

/// A generator that counts how often the server asks for its vocabulary size.
pub struct VocabCountingGen(pub(super) Arc<AtomicU64>);
impl ChatGenerator for VocabCountingGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed);
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

pub fn router_for(generator: Arc<dyn ChatGenerator>) -> Router {
    build_router(AppState::new(
        generator,
        "m",
        1,
        Arc::new(Config::default()),
    ))
}

/// A generator that records the tenant each request reached it with, on both generation routes.
struct TenantRecorder(std::sync::Mutex<Vec<Option<u32>>>);
impl ChatGenerator for TenantRecorder {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.0.lock().unwrap().push(params.tenant);
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }

    fn complete(
        &self,
        _prompt: &str,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        self.0.lock().unwrap().push(params.tenant);
        on_text("ok");
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// Each API key is its own tenant when the prefix cache is kept apart per key, on every
/// generating route alike: the same key is the same tenant every time, two keys are two, and
/// the tenant is a position, never the token. Unset, that is the case with more than one key; the
/// setting decides either way when given.
#[tokio::test]
async fn the_tenant_follows_the_key_only_when_the_cache_is_partitioned() {
    let route = |uri: &str, key: &str| {
        let body = match uri {
            "/v1/chat/completions" => {
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#
            }
            "/v1/messages" => {
                r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#
            }
            _ => r#"{"model":"m","prompt":"hi"}"#,
        };
        let request = Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json");
        // The Messages API's clients send the key in a header of its own.
        let request = match uri {
            "/v1/messages" => request.header("x-api-key", key),
            _ => request.header("authorization", format!("Bearer {key}")),
        };
        request.body(Body::from(body)).unwrap()
    };
    let two = ["alpha", "beta"];
    // An empty entry is no key: this is one.
    let one = ["alpha", ""];
    let apart = [Some(0), Some(1), Some(0), Some(1), Some(0), Some(1)];
    for (keys, per_key, want) in [
        (two, None, apart),
        (two, Some(true), apart),
        (two, Some(false), [None; 6]),
        (one, None, [None; 6]),
        (one, Some(true), [Some(0); 6]),
    ] {
        let rec = Arc::new(TenantRecorder(Default::default()));
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(keys.map(str::to_owned).to_vec());
        cfg.serve.prefix_cache_per_key = per_key;
        let router = build_router(AppState::new(rec.clone(), "m", 1, Arc::new(cfg)));
        for (uri, key) in [
            ("/v1/chat/completions", "alpha"),
            ("/v1/chat/completions", "beta"),
            ("/v1/completions", "alpha"),
            ("/v1/completions", "beta"),
            ("/v1/messages", "alpha"),
            ("/v1/messages", "beta"),
        ] {
            let key = if keys.contains(&key) { key } else { "alpha" };
            let resp = router.clone().oneshot(route(uri, key)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri} {key}");
        }
        assert_eq!(
            *rec.0.lock().unwrap(),
            want,
            "keys {keys:?}, serve.prefix_cache_per_key = {per_key:?}"
        );
    }
}

/// Two headers, or one twice: the Bearer key names the tenant, the first `x-api-key` is the one
/// read, and one that is not text is no key.
#[tokio::test]
async fn a_request_with_several_keys_has_one_tenant() {
    type Headers<'a> = &'a [(&'a str, &'a [u8])];
    let cases: &[(Headers, Option<u32>)] = &[
        (
            &[("authorization", b"Bearer alpha"), ("x-api-key", b"beta")],
            Some(0),
        ),
        (
            &[("x-api-key", b"alpha"), ("authorization", b"Bearer beta")],
            Some(1),
        ),
        (&[("x-api-key", b"beta"), ("x-api-key", b"alpha")], Some(1)),
        (&[("x-api-key", b"wrong"), ("x-api-key", b"alpha")], None),
        (&[("x-api-key", b"alpha\xff")], None),
        (
            &[("x-api-key", b"\xff"), ("authorization", b"Bearer beta")],
            Some(1),
        ),
    ];
    for &(headers, tenant) in cases {
        let rec = Arc::new(TenantRecorder(Default::default()));
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["alpha".into(), "beta".into()]);
        let router = build_router(AppState::new(rec.clone(), "m", 1, Arc::new(cfg)));
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json");
        for &(name, value) in headers {
            let value = axum::http::HeaderValue::from_bytes(value).unwrap();
            request = request.header(name, value);
        }
        let body = r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}"#;
        let resp = router.oneshot(request.body(Body::from(body)).unwrap());
        let status = resp.await.unwrap().status();
        match tenant {
            Some(_) => assert_eq!(status, StatusCode::OK, "{headers:?}"),
            None => assert_eq!(status, StatusCode::UNAUTHORIZED, "{headers:?}"),
        }
        let reached: Vec<_> = tenant.map(Some).into_iter().collect();
        assert_eq!(*rec.0.lock().unwrap(), reached, "{headers:?}");
    }
}

/// With the partition on and no key to partition by, the server refuses to start: it would look
/// on and do nothing. Keys that are all empty count as none, as they do for auth.
#[test]
fn a_partitioned_cache_without_a_key_is_refused_at_startup() {
    let mut cfg = Config::default();
    assert!(check_prefix_cache_partition(&cfg).is_ok(), "off, no key");
    cfg.serve.prefix_cache_per_key = Some(true);
    for keys in [None, Some(vec![]), Some(vec![String::new()])] {
        cfg.serve.api_keys = keys.clone();
        let e = check_prefix_cache_partition(&cfg).unwrap_err().to_string();
        assert!(e.contains("serve.api_keys"), "{keys:?}: {e}");
    }
    cfg.serve.api_keys = Some(vec!["k".into()]);
    assert!(check_prefix_cache_partition(&cfg).is_ok(), "on, one key");
}

/// The refusal is on the path every server start takes, before the port is bound.
#[tokio::test]
async fn serving_with_a_partitioned_cache_and_no_key_fails_before_binding() {
    let mut cfg = Config::default();
    cfg.serve.prefix_cache_per_key = Some(true);
    let state = AppState::headless("m", Arc::new(cfg));
    let e = serve_state(state, "127.0.0.1:0".parse().unwrap())
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("serve.api_keys"), "{e}");
}

/// The exposure check is on the path every server start takes, before the port is bound.
#[tokio::test]
async fn serving_off_loopback_with_no_key_and_no_list_fails_before_binding() {
    let state = AppState::headless("m", Arc::new(Config::default()));
    let served = tokio::time::timeout(
        Duration::from_secs(5),
        serve_state(state, "0.0.0.0:0".parse().unwrap()),
    )
    .await
    .expect("the server started");
    let e = served.unwrap_err().to_string();
    assert!(e.contains("serve.allowed_hosts"), "{e}");
}

/// `serve_listener_with_shutdown` serves on its listener and ends when its stop future resolves,
/// without the process's shutdown latch: a caller running another process beside the server
/// stops it with that future the moment the child exits.
#[tokio::test]
async fn serve_listener_with_shutdown_stops_when_its_stop_future_resolves() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(serve_listener_with_shutdown(
        Arc::new(EchoGen("probe")),
        "probe-model".into(),
        listener,
        1,
        Arc::new(Config::default()),
        async move {
            let _ = stop_rx.await;
        },
    ));

    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    conn.write_all(req.as_bytes()).await.unwrap();
    let mut raw = String::new();
    conn.read_to_string(&mut raw).await.unwrap();
    assert!(
        raw.starts_with("HTTP/1.1 200"),
        "the server was running before its stop: {raw}"
    );

    stop_tx.send(()).unwrap();
    let served = tokio::time::timeout(Duration::from_secs(5), server)
        .await
        .expect("the server stopped once its stop future resolved")
        .expect("the server task did not panic");
    served.expect("a clean stop");
    assert!(
        tokio::net::TcpStream::connect(addr).await.is_err(),
        "the stopped server no longer accepts connections"
    );
}

/// `serve_listener` serves on an already-bound listener without rebinding, populates the bound
/// address for the `Host` check, and enforces the same startup config checks as [`serve`].
#[tokio::test]
async fn serve_listener_serves_on_an_already_bound_listener() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(serve_listener(
        Arc::new(EchoGen("probe")),
        "probe-model".into(),
        listener,
        1,
        Arc::new(Config::default()),
    ));

    let get = |path: &'static str, host: String| async move {
        let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!("GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
        conn.write_all(req.as_bytes()).await.unwrap();
        let mut raw = String::new();
        conn.read_to_string(&mut raw).await.unwrap();
        let (head, body) = raw.split_once("\r\n\r\n").expect("an HTTP response");
        let status: u16 = head
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("a status line");
        (status, body.to_owned())
    };

    let (health_status, _) =
        tokio::time::timeout(Duration::from_secs(5), get("/health", addr.to_string()))
            .await
            .expect("timed out waiting for /health");
    assert_eq!(health_status, 200);

    let (models_status, models_body) =
        tokio::time::timeout(Duration::from_secs(5), get("/v1/models", addr.to_string()))
            .await
            .expect("timed out waiting for /v1/models");
    assert_eq!(models_status, 200, "{models_body}");
    let json: serde_json::Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(json["data"][0]["id"], "probe-model");

    let (rebinding_status, rebinding_body) = tokio::time::timeout(
        Duration::from_secs(5),
        get("/v1/models", "evil.example".to_owned()),
    )
    .await
    .expect("timed out waiting for refused /v1/models");
    assert_eq!(rebinding_status, 403, "{rebinding_body}");

    server.abort();
    let _ = server.await;

    let mut cfg = Config::default();
    cfg.serve.prefix_cache_per_key = Some(true);
    let bad_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let e = serve_listener(
        Arc::new(EchoGen("probe")),
        "probe-model".into(),
        bad_listener,
        1,
        Arc::new(cfg),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(e.contains("serve.api_keys"), "{e}");
}

/// The SSE frames of a streamed response, `data:` payloads in order.
pub async fn sse_frames(resp: Response) -> Vec<String> {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::to_owned))
        .collect()
}

/// A body over the size limit is `413` and a body without a JSON content type `415` — not the `400`
/// a malformed body gets — still in the OpenAI error envelope.
#[tokio::test]
async fn oversized_and_untyped_bodies_keep_their_status() {
    let huge = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
        "x".repeat(3 << 20)
    );
    let resp = post_chat(router_for(Arc::new(EchoGen("a"))), &huge).await;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        body_json(resp).await["error"]["type"],
        "invalid_request_error"
    );

    let resp = router_for(Arc::new(EchoGen("a")))
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .body(Body::from(
                    r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    assert_eq!(
        body_json(resp).await["error"]["type"],
        "invalid_request_error"
    );

    // Malformed JSON stays a 400.
    let resp = post_chat(router_for(Arc::new(EchoGen("a"))), "{not json").await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

/// The bearer check runs on the headers, before the body is read. A client without a token whose
/// body never finishes arriving still gets its 401 at once.
#[tokio::test]
async fn the_bearer_check_does_not_wait_for_the_body() {
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
    let router = build_router(AppState::new(g, "m", 1, Arc::new(cfg)));
    let never = futures_util::stream::pending::<Result<axum::body::Bytes, std::io::Error>>();
    let resp = tokio::time::timeout(
        Duration::from_secs(2),
        router.oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from_stream(never))
                .unwrap(),
        ),
    )
    .await
    .expect("an unauthenticated request waited for its body")
    .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

/// Records the `response_format` each `chat` call was handed.
#[derive(Default)]
pub struct FormatProbe(pub(super) std::sync::Mutex<Vec<Option<ResponseFormat>>>);
impl ChatGenerator for FormatProbe {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&ToolChoice>,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.0.lock().unwrap().push(params.response_format.clone());
        on_delta(Delta::Content("{}".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// `serve.max_body_bytes` is the body limit — a body over it is a `413`, one under it is
/// served — and a zero from a file means the default rather than refusing everything.
#[tokio::test]
async fn the_body_limit_is_configurable() {
    let mut cfg = Config::default();
    cfg.serve.max_body_bytes = 1024;
    let router = build_router(AppState::new(Arc::new(EchoGen("a")), "m", 1, Arc::new(cfg)));
    let body = |n: usize| {
        format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"{}"}}]}}"#,
            "x".repeat(n)
        )
    };
    let resp = post_chat(router.clone(), &body(2048)).await;
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        body_json(resp).await["error"]["type"],
        "invalid_request_error"
    );
    assert_eq!(post_chat(router, &body(512)).await.status(), StatusCode::OK);

    let mut zero = Config::default();
    zero.serve.max_body_bytes = 0;
    assert_eq!(max_body_bytes(&zero), 2 << 20);
}

/// Multiple replicas sharing one wire `model_id` appear ONCE in `GET /v1/models` and alternate
/// cleanly round-robin across idle replicas.
#[tokio::test]
async fn multiple_replicas_deduplicate_models_list_and_round_robin_when_idle() {
    let r0: Arc<dyn ChatGenerator> = Arc::new(EchoGen("rep0"));
    let r1: Arc<dyn ChatGenerator> = Arc::new(EchoGen("rep1"));
    let other: Arc<dyn ChatGenerator> = Arc::new(EchoGen("gemma"));
    let state = AppState::multi(
        vec![
            ("qwen3".into(), r0, 2),
            ("qwen3".into(), r1, 2),
            ("gemma".into(), other, 1),
        ],
        Arc::new(Config::default()),
    );
    let router = build_router(state);

    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let list = body_json(resp).await;
    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["qwen3", "gemma"]);

    let req_body = r#"{"model":"qwen3","messages":[{"role":"user","content":"hi"}]}"#;
    let mut replies = Vec::new();
    for _ in 0..4 {
        let resp = post_chat(router.clone(), req_body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let j = body_json(resp).await;
        replies.push(
            j["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_owned(),
        );
    }
    assert_eq!(
        replies,
        vec!["from:rep0", "from:rep1", "from:rep0", "from:rep1"]
    );
}

/// When one replica is busy (holding slot permits), new requests route to the least-loaded
/// replica rather than round-robinning onto the busy one. Equal available permits break ties by
/// lowest busy count, then shortest queue.
#[tokio::test]
async fn replica_routing_prefers_least_loaded_replica() {
    let r0: Arc<dyn ChatGenerator> = Arc::new(EchoGen("rep0"));
    let r1: Arc<dyn ChatGenerator> = Arc::new(EchoGen("rep1"));
    let state = AppState::multi(
        vec![("qwen3".into(), r0, 2), ("qwen3".into(), r1, 2)],
        Arc::new(Config::default()),
    );
    let router = build_router(state.clone());
    let req_body = r#"{"model":"qwen3","messages":[{"role":"user","content":"hi"}]}"#;

    // Hold a slot permit on replica 0: all incoming requests must go to replica 1.
    let held0 = state.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    for _ in 0..3 {
        let resp = post_chat(router.clone(), req_body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let j = body_json(resp).await;
        assert_eq!(j["choices"][0]["message"]["content"], "from:rep1");
    }
    drop(held0);

    // Hold a slot permit on replica 1: all incoming requests must go to replica 0.
    let held1 = state.manager.models()[1]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    for _ in 0..3 {
        let resp = post_chat(router.clone(), req_body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let j = body_json(resp).await;
        assert_eq!(j["choices"][0]["message"]["content"], "from:rep0");
    }
    drop(held1);

    // Tie-breaker 1: equal available permits (2 vs 2), prefer lower busy count (0 vs 2).
    let het = AppState::multi(
        vec![
            ("m".into(), Arc::new(EchoGen("big")), 4),
            ("m".into(), Arc::new(EchoGen("small")), 2),
        ],
        Arc::new(Config::default()),
    );
    let _p1 = het.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    let _p2 = het.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    for _ in 0..3 {
        let picked = het.route("m");
        assert_eq!(
            picked.resident_engine().unwrap().status().device.as_deref(),
            Some("dev-small")
        );
    }

    // Tie-breaker 2: both saturated (0 available, 1 busy), prefer lower queued count.
    let sat = AppState::multi(
        vec![
            ("m".into(), Arc::new(EchoGen("q0")), 1),
            ("m".into(), Arc::new(EchoGen("q1")), 1),
        ],
        Arc::new(Config::default()),
    );
    let _s0 = sat.manager.models()[0]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    let _s1 = sat.manager.models()[1]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    sat.manager.models()[0]
        .stats
        .queued
        .store(2, Ordering::Relaxed);
    for _ in 0..3 {
        let picked = sat.route("m");
        assert_eq!(
            picked.resident_engine().unwrap().status().device.as_deref(),
            Some("dev-q1")
        );
    }
}

/// `/health` turns 503 if any replica of a replicated model is poisoned.
#[tokio::test]
async fn health_turns_503_when_any_replica_is_poisoned() {
    let flag = Arc::new(AtomicBool::new(false));
    let r0: Arc<dyn ChatGenerator> = Arc::new(EchoGen("rep0"));
    let r1: Arc<dyn ChatGenerator> = Arc::new(PoisonableGen(flag.clone()));
    let router = build_router(AppState::multi(
        vec![("qwen3".into(), r0, 1), ("qwen3".into(), r1, 1)],
        Arc::new(Config::default()),
    ));
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    flag.store(true, Ordering::SeqCst);
    let resp = router
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// A poisoned replica never steals traffic from a healthy replica, even when the healthy replica
/// has busy slots while the poisoned replica holds no permits.
#[tokio::test]
async fn replica_routing_deprioritises_poisoned_replica_even_when_healthy_is_busy() {
    let poisoned = Arc::new(AtomicBool::new(true));
    let r0: Arc<dyn ChatGenerator> = Arc::new(PoisonableGen(poisoned));
    let r1: Arc<dyn ChatGenerator> = Arc::new(EchoGen("healthy"));
    let state = AppState::multi(
        vec![("qwen3".into(), r0, 2), ("qwen3".into(), r1, 2)],
        Arc::new(Config::default()),
    );
    // Hold a slot permit on the healthy replica so it has fewer available permits than the
    // poisoned replica; routing must still select the healthy replica every time.
    let _held = state.manager.models()[1]
        .slots
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    for _ in 0..4 {
        let picked = state.route("qwen3");
        assert!(!picked.is_poisoned());
        assert_eq!(
            picked.resident_engine().unwrap().status().device.as_deref(),
            Some("dev-healthy")
        );
    }
}

// --- the log ------------------------------------------------------------

/// From now on, keep the thread that logs a line holding `text` for `time`.
pub fn stall_logging(text: &'static str, time: Duration) {
    infr_testkit::log_capture::stall_on(text, time);
}

/// Start capturing the process's log, once however many tests ask.
pub fn capture_log() {
    infr_testkit::log_capture::install();
}

/// The lines captured so far.
pub fn logged() -> Vec<String> {
    infr_testkit::log_capture::global_lines()
}
