use super::*;
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// The prompt budget [`RawGen`] counts against, in its tokens (one per byte).
const RAW_PROMPT_MAX_TOKENS: u32 = 64;

/// Echoes the raw prompt back in two pieces, so a test sees exactly what reached `complete`,
/// and keeps the params it was handed. It counts one token per prompt byte against
/// [`RAW_PROMPT_MAX_TOKENS`], and refuses an empty prompt the way the engine does — with an error
/// that is not the request's typed fault.
#[derive(Default)]
struct RawGen {
    seen: std::sync::Mutex<Option<GenParams>>,
}
impl ChatGenerator for RawGen {
    fn status(&self) -> GeneratorStatus {
        GeneratorStatus {
            backend: "cpu",
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }
    fn vocab_size(&self) -> usize {
        1000
    }
    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::bail!("chat not used")
    }
    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<PreparedRequest>> {
        Ok(Some(PreparedRequest::new(
            prompt.len() as u32,
            Some(RAW_PROMPT_MAX_TOKENS),
            (),
        )))
    }
    fn complete(
        &self,
        prompt: &str,
        params: &GenParams,
        _: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::ensure!(!prompt.is_empty(), "empty prompt: nothing to generate from");
        *self.seen.lock().unwrap() = Some(params.clone());
        on_text("got:");
        on_text(prompt);
        Ok(ChatOutcome {
            finish: Finish::Length,
            prompt_tokens: 4,
            completion_tokens: 2,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// A generator that reports one token's log probability and then its text.
struct LogprobCompleteGen;
impl ChatGenerator for LogprobCompleteGen {
    fn status(&self) -> GeneratorStatus {
        GeneratorStatus {
            backend: "cpu",
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }
    fn vocab_size(&self) -> usize {
        1000
    }
    fn supports_logprobs(&self) -> bool {
        true
    }
    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::bail!("chat not used")
    }
    fn complete_with_logprobs(
        &self,
        _prompt: &str,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
        on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
    ) -> anyhow::Result<ChatOutcome> {
        assert!(params.logprobs, "the server only asks when requested");
        on_logprob(crate::tests::hi_logprob(params.top_logprobs));
        on_text("hi");
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

fn router() -> Router {
    router_for(Arc::new(RawGen::default()))
}

fn router_for(g: Arc<dyn ChatGenerator>) -> Router {
    build_router(AppState::new(g, "m", 1, Arc::new(Config::default())))
}

async fn post(body: &str) -> (StatusCode, String) {
    post_to(router(), body).await
}

async fn post_to(router: Router, body: &str) -> (StatusCode, String) {
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn returns_a_text_completion() {
    let (st, body) = post(r#"{"model":"m","prompt":"<|fim_prefix|>x"}"#).await;
    assert_eq!(st, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert!(v["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(v["choices"][0]["text"], "got:<|fim_prefix|>x");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["total_tokens"], 6);
}

#[tokio::test]
async fn echo_prepends_the_prompt_and_array_prompt_is_accepted() {
    let (_, body) = post(r#"{"prompt":["hi"],"echo":true}"#).await;
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["text"], "higot:hi");
}

/// An empty `prompt` array is a missing prompt, not a batch of several.
#[tokio::test]
async fn an_empty_prompt_array_answers_prompt_is_required() {
    for body in [r#"{"prompt":[]}"#, r#"{"model":"m"}"#] {
        let (st, out) = post(body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["param"], "prompt", "{body}");
        assert_eq!(v["error"]["message"], "prompt is required", "{body}");
    }
}

/// `n`, `best_of` and the legacy `logprobs` count read a whole float as the integer, as the
/// chat route does, and a fractional one is a `400` naming the field.
#[tokio::test]
async fn whole_number_floats_are_accepted_for_the_count_fields() {
    for body in [
        r#"{"prompt":"a","n":1.0}"#,
        r#"{"prompt":"a","best_of":1.0}"#,
    ] {
        let (st, out) = post(body).await;
        assert_eq!(st, StatusCode::OK, "{body}: {out}");
    }
    // The count needs a generator that serves log probabilities.
    let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
    let router = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let (st, out) = post_to(router, r#"{"prompt":"a","logprobs":2.0}"#).await;
    assert_eq!(st, StatusCode::OK, "logprobs 2.0: {out}");
    for (body, param) in [
        (r#"{"prompt":"a","n":1.5}"#, "n"),
        (r#"{"prompt":"a","best_of":"1"}"#, "best_of"),
        (r#"{"prompt":"a","logprobs":1.5}"#, "logprobs"),
        (r#"{"prompt":"a","logprobs":-1}"#, "logprobs"),
        (r#"{"prompt":"a","n":2.0}"#, "n"),
        (r#"{"prompt":"a","n":0}"#, "n"),
        (r#"{"prompt":"a","logprobs":21}"#, "logprobs"),
        (r#"{"prompt":"a","best_of":-1}"#, "best_of"),
        // A bad count is refused even when `top_logprobs` is sent beside it.
        (
            r#"{"prompt":"a","logprobs":"x","top_logprobs":2}"#,
            "logprobs",
        ),
        (
            r#"{"prompt":"a","logprobs":1.5,"top_logprobs":2}"#,
            "logprobs",
        ),
        (
            r#"{"prompt":"a","logprobs":-1,"top_logprobs":2}"#,
            "logprobs",
        ),
        (
            r#"{"prompt":"a","logprobs":{},"top_logprobs":0}"#,
            "logprobs",
        ),
    ] {
        // Through the generator that serves log probabilities, so a `logprobs` the validation
        // lets by is not refused later for want of one.
        let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
        let router = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
        let (st, out) = post_to(router, body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["param"], param, "{body}");
        if body.contains(r#""n":0"#) {
            assert_eq!(v["error"]["message"], "n must be >= 1, got 0", "{body}");
        }
    }
}

#[tokio::test]
async fn streams_chunks_then_finish_then_done() {
    let (st, body) = post(r#"{"prompt":"a","stream":true}"#).await;
    assert_eq!(st, StatusCode::OK);
    let frames: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"));
    let first: serde_json::Value = serde_json::from_str(frames[0]).unwrap();
    assert_eq!(first["object"], "text_completion");
    assert_eq!(first["choices"][0]["text"], "got:");
    let fin: serde_json::Value = serde_json::from_str(frames[frames.len() - 2]).unwrap();
    assert_eq!(fin["choices"][0]["finish_reason"], "length");
}

/// The legacy route's `logprobs` is a COUNT, not the chat route's flag: an integer must be
/// accepted as `top_logprobs`, not turned into a serde `400` with no field named.
#[tokio::test]
async fn the_legacy_integer_logprobs_spelling_is_accepted() {
    for body in [
        r#"{"model":"m","prompt":"a","logprobs":2}"#,
        r#"{"model":"m","prompt":"a","logprobs":2,"top_logprobs":1}"#,
    ] {
        let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
        let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
        let resp = r
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{body}");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v["choices"][0]["logprobs"]["content"][0]["token"], "hi",
            "{body}"
        );
    }
}

/// The legacy `logprobs: 0` asks for the chosen tokens' log probabilities with no
/// alternatives: entries with an empty `top_logprobs`, not "off" and not a `400`.
#[tokio::test]
async fn a_zero_legacy_logprobs_count_returns_entries_without_alternatives() {
    for body in [
        r#"{"model":"m","prompt":"a","logprobs":0}"#,
        r#"{"model":"m","prompt":"a","logprobs":0,"stream":true}"#,
    ] {
        let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
        let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
        let resp = r
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{body}");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let body_text = String::from_utf8(bytes.to_vec()).unwrap();
        let v: serde_json::Value = match body_text.strip_prefix("data: ") {
            Some(_) => body_text
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|f| *f != "[DONE]")
                .map(|f| serde_json::from_str::<serde_json::Value>(f).unwrap())
                .find(|v| v["choices"][0]["text"] == "hi")
                .expect("a text chunk"),
            None => serde_json::from_str(&body_text).unwrap(),
        };
        let lp = &v["choices"][0]["logprobs"]["content"][0];
        assert_eq!(lp["token"], "hi", "{body}");
        assert_eq!(lp["logprob"], -0.25, "{body}");
        assert_eq!(lp["top_logprobs"], serde_json::json!([]), "{body}");
    }
}

/// `echo` returns the prompt ahead of the reply, but the entries are the generated tokens'
/// only: they spell the text after the prompt.
#[tokio::test]
async fn echoed_prompt_text_carries_no_entries() {
    let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
    let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let resp = r
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","prompt":"say ","echo":true,"logprobs":1}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let text = v["choices"][0]["text"].as_str().unwrap();
    let spelled: String = v["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["token"].as_str().unwrap())
        .collect();
    assert_eq!(text, "say hi");
    assert_eq!(spelled, "hi");
}

#[tokio::test]
async fn logprobs_are_returned_on_a_text_completion() {
    let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
    let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let resp = r
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","prompt":"a","logprobs":true,"top_logprobs":1}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["choices"][0]["text"], "hi");
    let lp = &v["choices"][0]["logprobs"]["content"][0];
    assert_eq!(lp["token"], "hi");
    assert_eq!(lp["logprob"], -0.25);
    assert_eq!(lp["top_logprobs"][0]["token"], "ho");
}

#[tokio::test]
async fn streaming_completion_logprobs_ride_the_text_chunk() {
    let g: Arc<dyn ChatGenerator> = Arc::new(LogprobCompleteGen);
    let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let resp = r
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","prompt":"a","stream":true,"logprobs":true,"top_logprobs":1}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let chunk = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|f| *f != "[DONE]")
        .map(|f| serde_json::from_str::<serde_json::Value>(f).unwrap())
        .find(|v| v["choices"][0]["text"] == "hi")
        .expect("a text chunk");
    assert_eq!(chunk["choices"][0]["logprobs"]["content"][0]["token"], "hi");
}

#[tokio::test]
async fn bad_requests_are_openai_400s() {
    for (body, param) in [
        (r#"{"model":"m"}"#, "prompt"),
        (r#"{"prompt":["a","b"]}"#, "prompt"),
        (r#"{"prompt":[1,2]}"#, "prompt"),
        (r#"{"prompt":"a","n":2}"#, "n"),
        (r#"{"prompt":"a","suffix":"b"}"#, "suffix"),
        (r#"{"prompt":"a","logprobs":true}"#, "logprobs"),
        (r#"{"prompt":"a","top_logprobs":2}"#, "top_logprobs"),
        (r#"{"prompt":"a","temperature":9}"#, "temperature"),
        (r#"{"prompt":"a","best_of":3}"#, "best_of"),
        (r#"{"prompt":"a","logprobs":21}"#, "logprobs"),
        (r#"{"prompt":"a","logit_bias":{"1":-150}}"#, "logit_bias"),
        (r#"{"prompt":"a","logit_bias":{"2000":-1}}"#, "logit_bias"),
        (r#"{"prompt":"a","repeat_penalty":1e-40}"#, "repeat_penalty"),
        (r#"{"prompt":"a","repeat_last_n":-1}"#, "repeat_last_n"),
        (r#"{"prompt":"a","repeat_last_n":1.5}"#, "repeat_last_n"),
        (r#"{"prompt":"a","repeat_last_n":"64"}"#, "repeat_last_n"),
    ] {
        let (st, out) = post(body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["param"], param, "{body}");
    }
}

#[tokio::test]
async fn stream_options_include_usage_appends_the_usage_chunk() {
    let (_, body) =
        post(r#"{"prompt":"a","stream":true,"stream_options":{"include_usage":true}}"#).await;
    let frames: Vec<&str> = body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"));
    let usage: serde_json::Value = serde_json::from_str(frames[frames.len() - 2]).unwrap();
    assert_eq!(usage["choices"], serde_json::json!([]));
    assert_eq!(usage["usage"]["total_tokens"], 6);
}

#[tokio::test]
async fn backend_without_complete_is_a_400() {
    let g: Arc<dyn ChatGenerator> = Arc::new(super::super::tests::EchoGen("x"));
    let r = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let resp = r
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"prompt":"a"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["param"], "model");
}

/// An empty prompt whose count is known to be zero is the request's fault, refused before it
/// queues: a `400` naming `prompt`, on a stream too.
#[tokio::test]
async fn an_empty_prompt_is_a_400_naming_prompt() {
    for body in [r#"{"prompt":""}"#, r#"{"prompt":[""],"stream":true}"#] {
        let (st, out) = post(body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(v["error"]["param"], "prompt", "{body}");
    }
}

/// Cannot count a raw prompt. With `bos` it adds a token to every prompt, so an empty one
/// generates; without, it refuses an empty prompt as [`ChatGenerator::complete`] asks.
struct UncountedGen {
    bos: bool,
}
impl ChatGenerator for UncountedGen {
    fn status(&self) -> GeneratorStatus {
        RawGen::default().status()
    }
    fn vocab_size(&self) -> usize {
        1000
    }
    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::bail!("chat not used")
    }
    fn complete(
        &self,
        prompt: &str,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        if prompt.is_empty() && !self.bos {
            return Err(ParamError::empty_prompt().into());
        }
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

/// Without a count the server does not guess: an empty prompt goes on to what any prompt would
/// get — a model that adds a BOS generates from it, the generator's typed refusal is a `400`
/// naming `prompt` (an error frame once a stream's `200` is out, as on the chat route), and no
/// model loaded is the same error as for any other prompt.
#[tokio::test]
async fn without_a_count_an_empty_prompt_gets_what_any_prompt_would() {
    let (st, out) = post_to(
        router_for(Arc::new(UncountedGen { bos: true })),
        r#"{"prompt":""}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{out}");

    let no_bos = || router_for(Arc::new(UncountedGen { bos: false }));
    let (st, out) = post_to(no_bos(), r#"{"prompt":""}"#).await;
    assert_eq!(st, StatusCode::BAD_REQUEST, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["error"]["param"], "prompt");
    let (st, out) = post_to(no_bos(), r#"{"prompt":"","stream":true}"#).await;
    assert_eq!(st, StatusCode::OK);
    let frame = out
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .find(|f| f.contains("\"error\""))
        .expect("an error frame");
    let v: serde_json::Value = serde_json::from_str(frame).unwrap();
    assert_eq!(v["error"]["param"], "prompt");

    let headless = || build_router(AppState::headless("m", Arc::new(Config::default())));
    let (empty, _) = post_to(headless(), r#"{"prompt":""}"#).await;
    let (text, _) = post_to(headless(), r#"{"prompt":"a"}"#).await;
    assert_eq!(empty, text);
    assert_eq!(empty, StatusCode::INTERNAL_SERVER_ERROR);
}

/// A prompt past the model's budget names `prompt`, the budget and the prompt's own count — on a
/// stream too, where it must still be a `400` and not a `200` with an error frame.
#[tokio::test]
async fn an_over_long_prompt_names_prompt_and_both_counts() {
    let long = "x".repeat(RAW_PROMPT_MAX_TOKENS as usize + 1);
    for stream in [false, true] {
        let body = format!(r#"{{"prompt":"{long}","stream":{stream}}}"#);
        let (st, out) = post(&body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "stream={stream}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["param"], "prompt");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.contains(&format!(
                "maximum context length is {RAW_PROMPT_MAX_TOKENS} tokens"
            )),
            "{msg}"
        );
        assert!(
            msg.contains(&format!(
                "your prompt resulted in {} tokens",
                RAW_PROMPT_MAX_TOKENS + 1
            )),
            "{msg}"
        );
    }
    // At the budget exactly it fits.
    let fits = format!(
        r#"{{"prompt":"{}"}}"#,
        "x".repeat(RAW_PROMPT_MAX_TOKENS as usize)
    );
    assert_eq!(post(&fits).await.0, StatusCode::OK);
}

/// Cannot count a raw prompt, so the overflow comes from generation itself.
struct OverflowGen;
impl ChatGenerator for OverflowGen {
    fn status(&self) -> GeneratorStatus {
        RawGen::default().status()
    }
    fn vocab_size(&self) -> usize {
        1000
    }
    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        anyhow::bail!("chat not used")
    }
    fn complete(
        &self,
        _: &str,
        _: &GenParams,
        _: &Arc<AtomicBool>,
        _: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        Err(ContextLengthExceeded::prompt_too_long(INPUT, 8, 9).into())
    }
}

/// An overflow the generator reports names `prompt` too: a `400` when not streaming, the typed
/// error frame when streaming.
#[tokio::test]
async fn a_generator_reported_overflow_names_prompt() {
    let (st, out) = post_to(router_for(Arc::new(OverflowGen)), r#"{"prompt":"a"}"#).await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["error"]["param"], "prompt");
    assert_eq!(v["error"]["code"], "context_length_exceeded");

    let (st, out) = post_to(
        router_for(Arc::new(OverflowGen)),
        r#"{"prompt":"a","stream":true}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let frame = out
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .find(|f| f.contains("\"error\""))
        .expect("an error frame");
    let v: serde_json::Value = serde_json::from_str(frame).unwrap();
    assert_eq!(v["error"]["param"], "prompt");
    assert_eq!(v["error"]["code"], "context_length_exceeded");
}

/// `-1` for `max_tokens` and `seed` means unset, as on the chat route; any other negative is
/// still refused.
#[tokio::test]
async fn minus_one_max_tokens_and_seed_mean_unset() {
    let g = Arc::new(RawGen::default());
    let (st, out) = post_to(
        router_for(g.clone()),
        r#"{"prompt":"a","max_tokens":-1,"seed":-1}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK, "{out}");
    let seen = g.seen.lock().unwrap().clone().expect("complete ran");
    assert_eq!((seen.max_tokens, seen.seed), (None, None));
    let (st, _) = post_to(
        router_for(g.clone()),
        r#"{"prompt":"a","max_tokens":7,"seed":3}"#,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let seen = g.seen.lock().unwrap().clone().expect("complete ran");
    assert_eq!((seen.max_tokens, seen.seed), (Some(7), Some(3)));
    for bad in [r#""max_tokens":-2"#, r#""seed":-5"#] {
        let (st, _) = post(&format!(r#"{{"prompt":"a",{bad}}}"#)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}");
    }
}

/// OpenAI clients send `user` routinely; it is accepted and ignored, as on the chat route.
#[tokio::test]
async fn user_is_accepted_and_ignored() {
    let (st, out) = post(r#"{"prompt":"a","user":"u1"}"#).await;
    assert_eq!(st, StatusCode::OK, "{out}");
}

/// A token-id prompt is refused as one, not as a batch.
#[tokio::test]
async fn a_token_array_prompt_says_token_arrays_are_unsupported() {
    for body in [r#"{"prompt":[1,2]}"#, r#"{"prompt":[[1,2]]}"#] {
        let (st, out) = post(body).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{body}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["error"]["message"], TOKEN_ARRAY, "{body}");
    }
}

/// A body the extractor refuses keeps the status that says why.
#[tokio::test]
async fn a_body_without_a_json_content_type_keeps_its_415() {
    let resp = router()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .body(Body::from(r#"{"prompt":"a"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

/// Normal positive `repeat_penalty` values like `0.5` and `1.1` still pass on `/v1/completions`,
/// while subnormals whose reciprocal overflows are refused (covered in
/// `bad_requests_are_openai_400s`).
#[tokio::test]
async fn normal_repeat_penalty_values_pass() {
    for good in ["0.5", "1.1"] {
        let body = format!(r#"{{"prompt":"a","repeat_penalty":{good}}}"#);
        let (st, out) = post(&body).await;
        assert_eq!(st, StatusCode::OK, "{body}: {out}");
    }
}

/// Valid `repeat_last_n` values (`0`, `64`, `256`) pass through to `GenParams` on
/// `/v1/completions` (invalid values are covered in `bad_requests_are_openai_400s`).
#[tokio::test]
async fn repeat_last_n_passes_through_on_completions() {
    let g = Arc::new(RawGen::default());
    for (raw, want) in [
        ("null", None),
        ("0", Some(0)),
        ("64", Some(64)),
        ("256", Some(256)),
    ] {
        let body = format!(r#"{{"prompt":"a","repeat_last_n":{raw}}}"#);
        let (st, out) = post_to(router_for(g.clone()), &body).await;
        assert_eq!(st, StatusCode::OK, "{body}: {out}");
        let seen = g.seen.lock().unwrap().clone().expect("complete ran");
        assert_eq!(seen.repeat_last_n, want, "{body}");
    }
}

/// Bearer auth on `/v1/completions` is enforced by the router's `require_auth` middleware.
#[tokio::test]
async fn configured_api_keys_gate_the_completions_endpoint() {
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["s3cret".into()]);
    let state = AppState::new(Arc::new(RawGen::default()), "m", 1, Arc::new(cfg));
    let send = |auth: Option<&str>| {
        let mut b = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json");
        if let Some(a) = auth {
            b = b.header("authorization", a);
        }
        b.body(Body::from(r#"{"prompt":"a"}"#)).unwrap()
    };

    for auth in [None, Some("Bearer wrong")] {
        let resp = build_router(state.clone())
            .oneshot(send(auth))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "auth={auth:?}");
    }
    let resp = build_router(state)
        .oneshot(send(Some("Bearer s3cret")))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

/// The legacy route reads its integer fields as the chat route does.
#[test]
fn whole_number_floats_read_as_integers_here_too() {
    let r: CompletionRequest = serde_json::from_str(
        r#"{"model":"m","prompt":"p","max_tokens":7.0,"seed":5.0,"top_k":40.0}"#,
    )
    .unwrap();
    let params = GenParams::from_request(&r.sampling_shape()).unwrap();
    assert_eq!(
        (params.max_tokens, params.seed, params.top_k),
        (Some(7), Some(5), Some(40))
    );

    for bad in [r#""top_k":"40""#, r#""top_k":40.5"#] {
        let r: CompletionRequest =
            serde_json::from_str(&format!(r#"{{"model":"m","prompt":"p",{bad}}}"#)).unwrap();
        let err = GenParams::from_request(&r.sampling_shape()).unwrap_err();
        assert_eq!(err.param, "top_k", "{bad}: {err:?}");
    }
}

/// A request wrong in both of the ways that depend on the model is refused for the same one on
/// both routes.
#[tokio::test]
async fn both_routes_refuse_logprobs_before_logit_bias() {
    let wrong = r#""logprobs":true,"logit_bias":{"1000":1}"#;
    let (status, text) = post(&format!(r#"{{"model":"m","prompt":"hi",{wrong}}}"#)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let chat = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],{wrong}}}"#);
    let resp = crate::tests::post_chat(router(), &chat).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let chat = crate::tests::body_json(resp).await;
    assert_eq!(chat["error"]["param"], "logprobs");
    let text: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(text["error"]["param"], "logprobs");
}

#[tokio::test]
async fn stream_options_without_stream_is_a_400_on_completions() {
    let (status, text) = post(r#"{"prompt":"a","stream_options":{"include_usage":true}}"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "stream_options");
}

/// A completion's prompt is tokenized once during preparation and carried in [`PreparedRequest`]
/// straight to [`ChatGenerator::complete_prepared`], without falling back to the text-taking
/// `complete` / `complete_with_logprobs` paths.
#[tokio::test]
async fn a_prepared_completion_tokenizes_its_prompt_only_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Default)]
    struct SingleTokenizeGen {
        tokenizes: AtomicUsize,
        text_completes: AtomicUsize,
        seen_tokens: std::sync::Mutex<Vec<Vec<u32>>>,
    }

    impl ChatGenerator for SingleTokenizeGen {
        fn status(&self) -> GeneratorStatus {
            RawGen::default().status()
        }
        fn vocab_size(&self) -> usize {
            1000
        }
        fn chat(
            &self,
            _: &[ChatMessage],
            _: Option<&serde_json::Value>,
            _: Option<&ToolChoice>,
            _: &GenParams,
            _: &Arc<AtomicBool>,
            _: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            anyhow::bail!("chat not used")
        }
        fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<PreparedRequest>> {
            self.tokenizes.fetch_add(1, Ordering::Relaxed);
            let tokens: Vec<u32> = prompt.bytes().map(u32::from).collect();
            Ok(Some(PreparedRequest::new(
                tokens.len() as u32,
                Some(RAW_PROMPT_MAX_TOKENS),
                tokens,
            )))
        }
        fn complete(
            &self,
            _: &str,
            _: &GenParams,
            _: &Arc<AtomicBool>,
            _: &mut dyn FnMut(&str),
        ) -> anyhow::Result<ChatOutcome> {
            self.text_completes.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!("complete must not be called when prepare_completion returned state")
        }
        fn complete_with_logprobs(
            &self,
            _: &str,
            _: &GenParams,
            _: &Arc<AtomicBool>,
            _: &mut dyn FnMut(&str),
            _: &mut dyn FnMut(infr_chat::TokenLogprob),
        ) -> anyhow::Result<ChatOutcome> {
            self.text_completes.fetch_add(1, Ordering::Relaxed);
            anyhow::bail!(
                "complete_with_logprobs must not be called when prepare_completion returned state"
            )
        }
        fn complete_prepared(
            &self,
            prepared: PreparedRequest,
            _prompt: &str,
            _params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_text: &mut dyn FnMut(&str),
            _on_logprob: &mut dyn FnMut(infr_chat::TokenLogprob),
        ) -> anyhow::Result<ChatOutcome> {
            let tokens = prepared
                .into_state::<Vec<u32>>()
                .expect("PreparedRequest must carry the tokenized prompt");
            let n = tokens.len() as u32;
            self.seen_tokens.lock().unwrap().push(tokens);
            on_text("ok");
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: n,
                completion_tokens: 1,
                ..Default::default()
            })
        }
    }

    for stream in [false, true] {
        let g = Arc::new(SingleTokenizeGen::default());
        let body = format!(r#"{{"model":"m","prompt":"hi","stream":{stream}}}"#);
        let (st, out) = post_to(router_for(g.clone()), &body).await;
        assert_eq!(st, StatusCode::OK, "stream={stream}: {out}");
        assert_eq!(
            g.tokenizes.load(Ordering::Relaxed),
            1,
            "stream={stream} must tokenize once"
        );
        assert_eq!(
            g.text_completes.load(Ordering::Relaxed),
            0,
            "stream={stream} must not re-enter text completion"
        );
        assert_eq!(
            *g.seen_tokens.lock().unwrap(),
            vec![vec![b'h' as u32, b'i' as u32]],
            "stream={stream}"
        );
    }
}
