use super::*;
use crate::tests::{
    EchoGen, FailGen, FormatProbe, LogprobGen, TEST_VOCAB, VocabCountingGen, body_json,
    capture_log, cpu_status, deadline_entry, multi_router, post_chat, router_for, sse_frames,
    stall_logging, test_ctx, user_msg,
};
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// Over HTTP, on both the unary and the streaming path: an image part and a numeric content
/// are a `400` naming `messages`, before any generator work; a replayed assistant turn with
/// `content: null` and `tool_calls` still gets its reply.
#[tokio::test]
async fn unsupported_message_content_is_a_400_naming_messages() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(Arc::new(AtomicU64::new(0))));
    let image = r#"[{"type":"text","text":"what is this"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]"#;
    for content in [image, "42", "true", r#"{"a":1}"#] {
        for stream in ["false", "true"] {
            let body = format!(
                r#"{{"model":"m","stream":{stream},"messages":[{{"role":"user","content":{content}}}]}}"#
            );
            let resp = post_chat(router_for(generator.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
            let v = body_json(resp).await;
            assert_eq!(v["error"]["param"], "messages", "{body}");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("not supported yet"), "{msg}");
        }
    }
    let body = r#"{"model":"m","messages":[
            {"role":"user","content":"list"},
            {"role":"assistant","content":null,"tool_calls":[
                {"id":"a1","type":"function","function":{"name":"ls","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"a1","content":"x"}]}"#;
    let resp = post_chat(router_for(generator), body).await;
    assert_eq!(resp.status(), StatusCode::OK);
}

/// An empty `messages` array is refused with a `400` naming `messages` on both unary and
/// streaming requests, without breaking earlier sampling-parameter validation.
#[tokio::test]
async fn empty_messages_is_a_400_naming_messages() {
    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    for stream in [false, true] {
        let body = format!(r#"{{"model":"m","stream":{stream},"messages":[]}}"#);
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(v["error"]["param"], "messages", "{body}");
    }
    // Sampling validation runs first, so an invalid sampling parameter still reports itself.
    let resp = post_chat(
        router_for(g),
        r#"{"model":"m","messages":[],"temperature":-1}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(body_json(resp).await["error"]["param"], "temperature");
}

/// Malformed replayed `tool_calls` (missing `function.name` or non-array shape) are refused
/// with a `400` naming `messages` instead of silently dropping the call while keeping its
/// answering `tool` message. `null` and `[]` remain accepted as no tool calls.
#[tokio::test]
async fn malformed_replayed_tool_calls_are_a_400_naming_messages() {
    for ok_tc in ["null", "[]"] {
        let raw = format!(r#"{{"role":"assistant","content":null,"tool_calls":{ok_tc}}}"#);
        let msg = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&raw).unwrap()).unwrap();
        assert!(msg.tool_calls.is_none(), "{raw}");
    }

    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    for bad_tc in [
        r#"[{"id":"a1","type":"function","function":{"arguments":"{}"}}]"#,
        r#"[{"id":"a1","type":"function","function":{"name":"","arguments":"{}"}}]"#,
        r#"[{"id":"a1","type":"function","function":{"name":42,"arguments":"{}"}}]"#,
        r#"[{"id":"a1","type":"function"}]"#,
        r#""not-an-array""#,
    ] {
        let dto_raw = format!(r#"{{"role":"assistant","content":null,"tool_calls":{bad_tc}}}"#);
        let err =
            dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&dto_raw).unwrap()).unwrap_err();
        assert_eq!(err.param, "messages", "{bad_tc}");

        let body = format!(
            r#"{{"model":"m","messages":[
                    {{"role":"user","content":"list"}},
                    {{"role":"assistant","content":null,"tool_calls":{bad_tc}}},
                    {{"role":"tool","tool_call_id":"a1","content":"x"}}]}}"#
        );
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{bad_tc}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{bad_tc}");
        assert_eq!(v["error"]["param"], "messages", "{bad_tc}");
    }
}

/// End-to-end: the non-streaming handler must surface the generator's REAL counts (EchoGen
/// reports 3 prompt + 2 completion), not a byte-length estimate.
#[tokio::test]
async fn non_streaming_usage_comes_from_generator() {
    let resp = multi_router()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["usage"]["prompt_tokens"], 3);
    assert_eq!(v["usage"]["completion_tokens"], 2);
    assert_eq!(v["usage"]["total_tokens"], 5);
}

/// The same rule over HTTP, so the wire really returns 400 and names the offending parameter.
#[tokio::test]
async fn forced_tool_choice_without_tools_is_a_400() {
    let resp = multi_router()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v = body_json(resp).await;
    assert_eq!(v["error"]["param"], "tool_choice");
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn empty_function_name_and_oversized_top_k_return_400() {
    let cases = [
        (
            r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":""}}]}"#,
            "tools",
        ),
        (
            r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"bash"}}],"tool_choice":{"type":"function","function":{"name":""}}}"#,
            "tool_choice",
        ),
        (
            r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"top_k":2147483648}"#,
            "top_k",
        ),
        (
            r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"top_k":40.5}"#,
            "top_k",
        ),
        (
            r#"{"model":"a","messages":[{"role":"user","content":"hi"}],"top_k":"40"}"#,
            "top_k",
        ),
    ];
    for (body, expected_param) in cases {
        let resp = multi_router()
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
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "body `{body}` should return 400"
        );
        let v = body_json(resp).await;
        assert_eq!(v["error"]["param"], expected_param);
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }
}

#[tokio::test]
async fn streaming_error_emits_error_frame_not_stop() {
    let g: Arc<dyn ChatGenerator> = Arc::new(FailGen);
    let router = build_router(AppState::new(g, "m", 1, Arc::new(Config::default())));
    let resp = router
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    // A terminal error frame is present, the stream is closed with [DONE], and NO finish chunk
    // ever claimed a clean "stop".
    assert!(text.contains("\"error\""), "missing error frame: {text}");
    assert!(
        text.contains("under request id ") && !text.contains("boom mid-stream"),
        "the frame names the request's id and not the error: {text}"
    );
    assert!(text.contains("[DONE]"), "sentinel missing: {text}");
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "an Err must not report a clean stop: {text}"
    );
}

/// A generator that refuses every request with a [`ParamError`], as a backend that cannot
/// apply a sampling field does.
struct RefusingGen;
impl ChatGenerator for RefusingGen {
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
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        Err(ParamError {
            param: "min_p",
            message: "min_p is not supported by the test backend".into(),
        }
        .into())
    }
}

/// A generator's [`ParamError`] is the request's fault: a 400 naming the field, and when
/// streaming a terminal error frame carrying the same, not a 500 or an anonymous failure.
#[tokio::test]
async fn a_generator_param_error_is_a_400_naming_the_field() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(RefusingGen);
    let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    let resp = post_chat(router_for(generator.clone()), &format!("{{{base}}}")).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "min_p");
    let resp = post_chat(
        router_for(generator),
        &format!(r#"{{{base},"stream":true}}"#),
    )
    .await;
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains(r#""param":"min_p""#), "{text}");
    assert!(text.contains("invalid_request_error"), "{text}");
}

/// A generator whose prompt was mostly served from the KV prefix cache: 20 prompt tokens, 19
/// of them cached, so only 1 was prefilled.
struct CachedPrefixGen;
impl ChatGenerator for CachedPrefixGen {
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
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 20,
            completion_tokens: 1,
            cached_tokens: 19,
            ..Default::default()
        })
    }
}

/// `usage.prompt_tokens` is the whole prompt and the cached part is reported under
/// `prompt_tokens_details.cached_tokens` — while the throughput counters still count only the
/// one token that was actually prefilled.
#[tokio::test]
async fn usage_counts_the_whole_prompt_and_reports_the_cached_part() {
    let g: Arc<dyn ChatGenerator> = Arc::new(CachedPrefixGen);
    let state = AppState::new(g, "m", 1, Arc::new(Config::default()));
    let stats = state.stats.clone();
    let resp = post_chat(
        build_router(state),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    let v = body_json(resp).await;
    assert_eq!(v["usage"]["prompt_tokens"], 20);
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 19);
    assert_eq!(v["usage"]["total_tokens"], 21);
    let w = stats.drain(Duration::from_secs(1));
    assert_eq!(w.prompt_tokens, 1, "only the prefilled token is throughput");
}

/// `stream_options.include_usage` ends the stream with one chunk carrying `usage` and an empty
/// `choices` array, after the finish chunk and before `[DONE]`. Without the option, no chunk
/// carries `usage`.
#[tokio::test]
async fn include_usage_ends_the_stream_with_a_usage_chunk() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,
                       "stream_options":{"include_usage":true}}"#;
    let frames = sse_frames(post_chat(router_for(Arc::new(CachedPrefixGen)), body).await).await;
    let n = frames.len();
    assert!(n >= 3, "{frames:?}");
    assert_eq!(frames[n - 1], "[DONE]");
    let usage: serde_json::Value = serde_json::from_str(&frames[n - 2]).unwrap();
    assert_eq!(usage["choices"], serde_json::json!([]), "{frames:?}");
    assert_eq!(usage["usage"]["prompt_tokens"], 20);
    assert_eq!(usage["usage"]["completion_tokens"], 1);
    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 19);
    let finish: serde_json::Value = serde_json::from_str(&frames[n - 3]).unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "stop", "{frames:?}");

    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let frames = sse_frames(post_chat(router_for(Arc::new(CachedPrefixGen)), body).await).await;
    assert!(
        frames.iter().all(|f| !f.contains("\"usage\"")),
        "usage was not asked for: {frames:?}"
    );
}

/// `logprobs` on a non-streaming chat reply: the chosen token's text, bytes and probability,
/// plus the requested alternatives.
#[tokio::test]
async fn logprobs_are_returned_on_the_non_streaming_choice() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true,"top_logprobs":1}"#;
    let v = body_json(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
    assert_eq!(v["choices"][0]["message"]["content"], "hi");
    let lp = &v["choices"][0]["logprobs"]["content"][0];
    assert_eq!(lp["id"], 7);
    assert_eq!(lp["token"], "hi");
    assert_eq!(lp["bytes"], serde_json::json!([104, 105]));
    assert_eq!(lp["logprob"], -0.25);
    assert_eq!(lp["top_logprobs"][0]["id"], 9);
    assert_eq!(lp["top_logprobs"][0]["token"], "ho");
    assert_eq!(lp["top_logprobs"][0]["logprob"], -1.5);
}

/// `top_logprobs: 0` asks for the chosen tokens' log probabilities with no alternatives.
#[tokio::test]
async fn zero_top_logprobs_returns_entries_without_alternatives() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true,"top_logprobs":0}"#;
    let v = body_json(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
    let lp = &v["choices"][0]["logprobs"]["content"][0];
    assert_eq!(lp["token"], "hi");
    assert_eq!(lp["logprob"], -0.25);
    assert_eq!(lp["top_logprobs"], serde_json::json!([]));
}

/// A streamed reply carries the token's logprob on the SAME chunk as its text, which is what
/// an OpenAI client pairs together.
#[tokio::test]
async fn logprobs_ride_the_streaming_text_chunk() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "stream":true,"logprobs":true,"top_logprobs":1}"#;
    let frames = sse_frames(post_chat(router_for(Arc::new(LogprobGen)), body).await).await;
    let chunk = frames
        .iter()
        .filter(|f| *f != "[DONE]")
        .map(|f| serde_json::from_str::<serde_json::Value>(f).unwrap())
        .find(|v| v["choices"][0]["delta"]["content"] == "hi")
        .expect("a content chunk");
    let lp = &chunk["choices"][0]["logprobs"]["content"][0];
    assert_eq!(lp["token"], "hi");
    assert_eq!(lp["logprob"], -0.25);
    assert_eq!(lp["top_logprobs"][0]["token"], "ho");
}

/// A backend that cannot report logprobs answers a `400` naming the field instead of a reply
/// without them.
#[tokio::test]
async fn logprobs_on_a_backend_without_them_is_a_400() {
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                       "logprobs":true}"#;
    let resp = post_chat(router_for(Arc::new(EchoGen("a"))), body).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v = body_json(resp).await;
    assert_eq!(v["error"]["param"], "logprobs");
}

/// A generator whose prompt does not fit the context.
struct OverflowGen;
impl ChatGenerator for OverflowGen {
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
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        Err(ContextLengthExceeded::prompt_too_long("messages", 8, 9).into())
    }
}

const OVERFLOW: &str = "This model's maximum context length is 8 tokens. However, your \
     messages resulted in 9 tokens. Please reduce the length of the messages.";

/// An over-long prompt is the client's to fix — `400 context_length_exceeded`, which OpenAI clients
/// act on, not the `500` they retry unchanged.
#[tokio::test]
async fn an_over_long_prompt_is_a_400_context_length_exceeded() {
    let resp = post_chat(
        router_for(Arc::new(OverflowGen)),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v = body_json(resp).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["code"], "context_length_exceeded");
    assert_eq!(v["error"]["param"], "messages");
    assert_eq!(v["error"]["message"], OVERFLOW);
}

/// On a stream the `200` is already out, so the over-long prompt arrives as the terminal error
/// frame — carrying the same typed error as the non-streaming `400`, not a generic `server_error` a
/// client cannot tell from a crash — and `[DONE]` still closes the stream.
#[tokio::test]
async fn an_over_long_prompt_on_a_stream_is_a_typed_error_frame() {
    let frames = sse_frames(
        post_chat(
            router_for(Arc::new(OverflowGen)),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        )
        .await,
    )
    .await;
    assert_eq!(
        frames.last().map(String::as_str),
        Some("[DONE]"),
        "{frames:?}"
    );
    let err: serde_json::Value = frames
        .iter()
        .filter_map(|f| serde_json::from_str::<serde_json::Value>(f).ok())
        .find(|v| v.get("error").is_some())
        .expect("an error frame");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["code"], "context_length_exceeded");
    assert_eq!(err["error"]["param"], "messages");
    assert_eq!(err["error"]["message"], OVERFLOW);
}

/// A generator that refuses every request as the client's fault, either before generating
/// (`prepare`) or — like a generator without a count — only from `chat`.
struct RefuseGen {
    in_count: bool,
    chats: AtomicU64,
}
impl RefuseGen {
    fn refusal() -> anyhow::Error {
        ParamError {
            param: "response_format",
            message: "response_format cannot be enforced: unsupported keyword".into(),
        }
        .into()
    }
}
impl ChatGenerator for RefuseGen {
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
        if self.in_count {
            Err(Self::refusal())
        } else {
            Ok(None)
        }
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
        self.chats.fetch_add(1, Ordering::Relaxed);
        Err(Self::refusal())
    }
}

/// A [`ParamError`] from a generator is the client's fault: a `400` naming the field. Raised
/// by `prepare` it is answered before the request is queued — a streamed request gets a
/// real `400`, and `chat` never runs. Raised only by `chat` (a generator that cannot count)
/// it is still a `400` unstreamed, and a typed error frame on a stream.
#[tokio::test]
async fn a_generator_param_error_is_a_400() {
    let body = |stream: bool| {
        format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        )
    };
    let early = Arc::new(RefuseGen {
        in_count: true,
        chats: AtomicU64::new(0),
    });
    for stream in [false, true] {
        let resp = post_chat(router_for(early.clone()), &body(stream)).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["param"], "response_format");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }
    assert_eq!(early.chats.load(Ordering::Relaxed), 0);

    let late = Arc::new(RefuseGen {
        in_count: false,
        chats: AtomicU64::new(0),
    });
    let resp = post_chat(router_for(late.clone()), &body(false)).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(body_json(resp).await["error"]["param"], "response_format");
    let frames = sse_frames(post_chat(router_for(late), &body(true)).await).await;
    let err: serde_json::Value = frames
        .iter()
        .filter_map(|f| serde_json::from_str::<serde_json::Value>(f).ok())
        .find(|v| v.get("error").is_some())
        .expect("an error frame");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "response_format");
}

/// A malformed tool is a `400` naming `tools`, and a named `tool_choice` for a tool not
/// offered a `400` naming `tool_choice` — both before the generator sees the request.
#[tokio::test]
async fn malformed_tools_and_unknown_tool_choices_are_400s_naming_the_field() {
    let probe = Arc::new(FormatProbe::default());
    for (extra, param) in [
        (r#""tools":[{"type":"function","function":{}}]"#, "tools"),
        (r#""tools":{"a":1}"#, "tools"),
        (
            r#""tools":[{"type":"function","function":{"name":"f"}}],
                   "tool_choice":{"type":"function","function":{"name":"g"}}"#,
            "tool_choice",
        ),
    ] {
        let body =
            format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],{extra}}}"#);
        let resp = post_chat(router_for(probe.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{extra}");
        assert_eq!(body_json(resp).await["error"]["param"], param, "{extra}");
    }
    assert!(probe.0.lock().unwrap().is_empty());
}

/// Makes one tool call, and keeps the request's abort latch for the test.
#[derive(Default)]
struct CallGen(std::sync::OnceLock<Arc<AtomicBool>>);

impl ChatGenerator for CallGen {
    fn status(&self) -> GeneratorStatus {
        cpu_status()
    }

    fn vocab_size(&self) -> usize {
        TEST_VOCAB
    }

    fn chat(
        &self,
        _: &[ChatMessage],
        _: Option<&serde_json::Value>,
        _: Option<&ToolChoice>,
        _: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        let _ = self.0.set(cancel.clone());
        on_delta(Delta::ToolCall {
            name: "weather".into(),
            arguments: "{}".into(),
        });
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
            ..Default::default()
        })
    }
}

/// A deadline that passes after a streamed tool-call reply finished, while its job still closes,
/// aborts nothing. The completion line holds the job past the deadline.
#[tokio::test]
async fn a_late_deadline_leaves_a_finished_tool_call_reply_alone() {
    const DEADLINE: Duration = Duration::from_secs(1);
    const HELD: Duration = DEADLINE.saturating_mul(2);
    capture_log();
    stall_logging(r#"model="late-timer" "#, HELD);
    let generator = Arc::new(CallGen::default());
    let ctx = ReqCtx {
        model_id: "late-timer".into(),
        ..test_ctx(Some(DEADLINE), true)
    };
    let started = Instant::now();
    let resp = streaming(
        deadline_entry(generator.clone()),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains(r#""finish_reason":"tool_calls""#), "{body}");
    assert!(started.elapsed() >= HELD, "the job was not held");
    let cancel = generator.0.get().expect("the generator ran");
    assert!(!cancel.load(Ordering::Relaxed), "the watchdog fired");
}
