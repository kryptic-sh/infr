use super::*;
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use tower::ServiceExt;

/// Router backed by a headless state — no Engine, so /health and /v1/models work
/// but /v1/chat/completions would return 500.  That's fine: we never call it here.
fn test_router() -> Router {
    build_router(AppState::headless(
        "test-model",
        Arc::new(Config::default()),
    ))
}

// --- HTTP endpoint tests (no Engine required) ---------------------------

#[tokio::test]
async fn test_health_returns_200() {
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
        _tool_choice: Option<&str>,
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
async fn test_models_returns_200_with_expected_shape() {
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
const TEST_VOCAB: usize = 1000;

/// What a test generator with nothing to say about its device reports.
fn cpu_status() -> GeneratorStatus {
    GeneratorStatus {
        backend: "cpu",
        device: None,
        ctx_per_slot: None,
        memory: None,
    }
}

/// A stub generator that streams back exactly one content delta naming the model it belongs to,
/// so a routing test can prove WHICH generator answered.
pub(crate) struct EchoGen(pub(crate) &'static str);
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
        _tool_choice: Option<&str>,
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
        })
    }
}

/// A generator that reports one token's log probability and then its text.
struct LogprobGen;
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
        _tool_choice: Option<&str>,
        params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        assert!(params.logprobs, "the server only asks when requested");
        let mut top = vec![infr_chat::TokenLogprobAlt {
            token: 9,
            text: "ho".into(),
            bytes: b"ho".to_vec(),
            logprob: -1.5,
        }];
        top.truncate(params.top_logprobs);
        on_delta(Delta::Logprob(infr_chat::TokenLogprob {
            token: 7,
            text: "hi".into(),
            bytes: b"hi".to_vec(),
            logprob: -0.25,
            top,
        }));
        on_delta(Delta::Content("hi".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }
}

fn multi_router() -> Router {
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

// --- ChatRequest serde round-trip tests --------------------------------

#[test]
fn chat_request_string_content_deserializes() {
    let raw = r#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#;
    let req: ChatRequest = serde_json::from_str(raw).unwrap();
    assert_eq!(req.messages[0].role, "user");
    assert_eq!(
        flatten_content(&req.messages[0].role, &req.messages[0].content).unwrap(),
        "hello"
    );
    assert!(!req.stream);
    assert!(req.tools.is_none());
    assert!(req.max_tokens.is_none());
}

#[test]
fn chat_request_array_content_deserializes_and_flattens() {
    let raw = r#"{
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type":"text","text":"hello"},
                    {"type":"text","text":" world"}
                ]
            }]
        }"#;
    let req: ChatRequest = serde_json::from_str(raw).unwrap();
    assert_eq!(
        flatten_content(&req.messages[0].role, &req.messages[0].content).unwrap(),
        "hello world"
    );
}

#[test]
fn chat_request_stream_flag() {
    let raw = r#"{"model":"m","messages":[],"stream":true}"#;
    let req: ChatRequest = serde_json::from_str(raw).unwrap();
    assert!(req.stream);
}

#[test]
fn chat_request_with_tools_and_max_tokens() {
    let raw = r#"{
            "model":"m","messages":[],
            "tools":[{"type":"function","function":{"name":"bash","description":"run bash"}}],
            "max_tokens":512
        }"#;
    let req: ChatRequest = serde_json::from_str(raw).unwrap();
    // The whole array arrives as sent: it is handed to the chat template verbatim, so a field
    // lost or reshaped here is a tool the model is never told about.
    assert_eq!(
        req.tools,
        Some(serde_json::json!([
            {"type": "function", "function": {"name": "bash", "description": "run bash"}}
        ]))
    );
    assert_eq!(req.max_tokens, Some(512));
    assert_eq!(req.max_completion_tokens, None);
    assert_eq!(req.tool_choice, None);
    assert!(req.messages.is_empty());
}

#[test]
fn chat_message_dto_with_tool_call_id_and_name() {
    let raw = r#"{"role":"tool","content":"result","tool_call_id":"tc_1","name":"bash"}"#;
    let msg: ChatMessageDto = serde_json::from_str(raw).unwrap();
    assert_eq!(msg.tool_call_id.as_deref(), Some("tc_1"));
    assert_eq!(msg.name.as_deref(), Some("bash"));
}

/// A replayed assistant `tool_calls[].id` survives into the engine message, so the chat
/// template can pair it with the `tool` result's `tool_call_id`.
#[test]
fn replayed_tool_call_keeps_its_id() {
    let raw = r#"{"role":"assistant","content":null,"tool_calls":[
            {"id":"a1B2c3D4e","type":"function",
             "function":{"name":"bash","arguments":"{\"cmd\":\"ls\"}"}},
            {"type":"function","function":{"name":"noid","arguments":"{}"}}]}"#;
    let msg = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(raw).unwrap()).unwrap();
    let calls = msg.tool_calls.expect("two calls parse");
    assert_eq!(calls[0].id.as_deref(), Some("a1B2c3D4e"));
    assert_eq!(calls[0].arguments, serde_json::json!({"cmd": "ls"}));
    assert_eq!(calls[1].id, None);
}

/// A float in a replayed tool call's arguments reaches the engine as the exact value the client
/// sent, so the chat template prints the same digits back: whether the arguments come as a
/// JSON string (the OpenAI shape) or as an object. Each of these lost its last digit when
/// serde_json parsed without `float_roundtrip` (`1e-25` became `9.999999999999999e-26`).
#[test]
fn replayed_tool_call_floats_survive_exactly() {
    let floats = ["1e-25", "905046994.6356679", "2.5788702084023933e-304"];
    let args = format!(
        r#"{{"a":{},"b":{},"c":[{}]}}"#,
        floats[0], floats[1], floats[2]
    );
    for arguments in [serde_json::to_string(&args).unwrap(), args.clone()] {
        let raw = format!(
            r#"{{"role":"assistant","content":null,"tool_calls":[
                {{"type":"function","function":{{"name":"f","arguments":{arguments}}}}}]}}"#
        );
        let msg = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(&raw).unwrap()).unwrap();
        let a = &msg.tool_calls.expect("one call")[0].arguments;
        let got = [&a["a"], &a["b"], &a["c"][0]].map(|v| v.as_f64().unwrap());
        let want = floats.map(|f| f.parse::<f64>().unwrap());
        assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{arguments}");
        // …and the prompt prints them back: bare (Python's `repr`) and through `tojson`.
        const PRINT: &str = "{% set a = messages[0].tool_calls[0].function.arguments %}\
            {{ a.a }} {{ a.b }} {{ a.c[0] }}|{{ a | tojson }}";
        let msgs = vec![serde_json::json!({"role": "assistant", "content": "",
            "tool_calls": [{"type": "function",
                            "function": {"name": "f", "arguments": a}}]})];
        let prompt =
            infr_chat::render_template(PRINT, msgs, serde_json::Value::Null, "", "", false, true)
                .unwrap();
        assert_eq!(
            prompt,
            format!(
                r#"{0} {1} {2}|{{"a": {0}, "b": {1}, "c": [{2}]}}"#,
                floats[0], floats[1], floats[2]
            )
        );
    }
}

/// The ids `serve` hands out are ones every supported template accepts when the client replays
/// them: Mistral's requires exactly nine alphanumerics. They are distinct per call and per
/// completion, and the same (cid, index) always yields the same id.
#[test]
fn minted_tool_call_ids_are_template_safe_and_distinct() {
    let mut seen = std::collections::HashSet::new();
    for _ in 0..1000 {
        let cid = make_id();
        for idx in 0..4 {
            let id = tool_call_id(&cid, idx);
            assert_eq!(id.len(), TOOL_CALL_ID_LEN, "{id}");
            assert!(id.bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
            assert!(seen.insert(id.clone()), "duplicate tool-call id {id}");
            assert_eq!(id, tool_call_id(&cid, idx));
        }
    }
}

// --- Non-streaming response serialization tests ------------------------

#[test]
fn chat_completion_response_stop_serializes() {
    let resp = ChatCompletionResponse {
        id: "chatcmpl-test".into(),
        object: "chat.completion",
        created: 1000,
        model: "test-model".into(),
        choices: vec![CompletionChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: Some("hello".into()),
                reasoning_content: None,
                tool_calls: None,
            },
            logprobs: None,
            finish_reason: "stop".into(),
        }],
        usage: UsageInfo {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        },
    };
    let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], "hello");
    // skip_serializing_if = None → field absent in JSON → serde_json gives Null on access
    assert!(v["choices"][0]["message"]["reasoning_content"].is_null());
    assert!(v["choices"][0]["message"]["tool_calls"].is_null());
}

#[test]
fn chat_completion_response_with_reasoning_content() {
    let resp = ChatCompletionResponse {
        id: "id".into(),
        object: "chat.completion",
        created: 0,
        model: "m".into(),
        choices: vec![CompletionChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: Some("answer".into()),
                reasoning_content: Some("I thought about it".into()),
                tool_calls: None,
            },
            logprobs: None,
            finish_reason: "stop".into(),
        }],
        usage: UsageInfo {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        },
    };
    let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        "I thought about it"
    );
    assert_eq!(v["choices"][0]["message"]["content"], "answer");
}

#[test]
fn chat_completion_response_tool_calls_finish_reason() {
    let resp = ChatCompletionResponse {
        id: "id".into(),
        object: "chat.completion",
        created: 0,
        model: "m".into(),
        choices: vec![CompletionChoice {
            index: 0,
            message: AssistantMessage {
                role: "assistant",
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![OAIToolCall {
                    index: 0,
                    id: "call_0".into(),
                    kind: "function",
                    function: OAIFunction {
                        name: "bash".into(),
                        arguments: r#"{"command":"ls"}"#.into(),
                    },
                }]),
            },
            logprobs: None,
            finish_reason: "tool_calls".into(),
        }],
        usage: UsageInfo {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
        },
    };
    let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let tc = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "bash");
    assert_eq!(tc["function"]["arguments"], r#"{"command":"ls"}"#);
    assert_eq!(tc["index"], 0);
    // content: None serializes as null
    assert!(v["choices"][0]["message"]["content"].is_null());
}

// --- Streaming chunk serialization tests --------------------------------

#[test]
fn streaming_chunk_role_delta() {
    let chunk = ChatCompletionChunk {
        id: "id".into(),
        object: "chat.completion.chunk",
        created: 0,
        model: "m".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaPayload {
                role: Some("assistant".into()),
                ..Default::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(v["object"], "chat.completion.chunk");
    assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
    // Other delta fields absent
    assert!(v["choices"][0]["delta"]["content"].is_null());
    assert!(v["choices"][0]["delta"]["reasoning_content"].is_null());
    assert!(v["choices"][0]["delta"]["tool_calls"].is_null());
    assert!(v["choices"][0]["finish_reason"].is_null());
}

#[test]
fn streaming_chunk_content_delta() {
    let chunk = ChatCompletionChunk {
        id: "id".into(),
        object: "chat.completion.chunk",
        created: 0,
        model: "m".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaPayload {
                content: Some("hello".into()),
                ..Default::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(v["choices"][0]["delta"]["content"], "hello");
    assert!(v["choices"][0]["delta"]["role"].is_null());
}

#[test]
fn streaming_chunk_reasoning_content_delta() {
    let chunk = ChatCompletionChunk {
        id: "id".into(),
        object: "chat.completion.chunk",
        created: 0,
        model: "m".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaPayload {
                reasoning_content: Some("thinking...".into()),
                ..Default::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(v["choices"][0]["delta"]["reasoning_content"], "thinking...");
    assert!(v["choices"][0]["delta"]["content"].is_null());
}

#[test]
fn streaming_chunk_tool_call_delta() {
    let chunk = ChatCompletionChunk {
        id: "id".into(),
        object: "chat.completion.chunk",
        created: 0,
        model: "m".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaPayload {
                tool_calls: Some(vec![OAIToolCall {
                    index: 0,
                    id: "call_0".into(),
                    kind: "function",
                    function: OAIFunction {
                        name: "bash".into(),
                        arguments: r#"{"cmd":"ls"}"#.into(),
                    },
                }]),
                ..Default::default()
            },
            logprobs: None,
            finish_reason: None,
        }],
        usage: None,
    };
    let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
    let tc = &v["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(tc["index"], 0);
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "bash");
}

#[test]
fn streaming_chunk_finish_reason() {
    let chunk = ChatCompletionChunk {
        id: "id".into(),
        object: "chat.completion.chunk",
        created: 0,
        model: "m".into(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: DeltaPayload::default(), // empty delta {}
            logprobs: None,
            finish_reason: Some("stop".into()),
        }],
        usage: None,
    };
    let v: serde_json::Value = serde_json::to_value(&chunk).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    // Empty delta: all fields None → absent in JSON
    assert!(v["choices"][0]["delta"]["content"].is_null());
    assert!(v["choices"][0]["delta"]["role"].is_null());
}

// --- /v1/models serialization test ------------------------------------

#[test]
fn models_response_serializes() {
    let resp = ModelsResponse {
        object: "list",
        data: vec![ModelCard {
            id: "my-model".into(),
            object: "model",
            owned_by: "local",
        }],
    };
    let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "my-model");
    assert_eq!(v["data"][0]["object"], "model");
    assert_eq!(v["data"][0]["owned_by"], "local");
}

// --- sampling param plumbing -------------------------------------------

fn req(raw: &str) -> ChatRequest {
    serde_json::from_str(raw).unwrap()
}

#[test]
fn absent_sampling_fields_stay_none() {
    // The whole point of Option-everything: a request that says nothing must not override the
    // process defaults (INFR_TEMP/TOP_K/TOP_P), i.e. today's behavior is preserved exactly.
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    ))
    .unwrap();
    assert_eq!(p, GenParams::default());
}

#[test]
fn sampling_fields_parse() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"temperature":0.0,"top_p":0.9,"top_k":40,"seed":42,
                "presence_penalty":0.5,"frequency_penalty":-0.25,"repeat_penalty":1.1,
                "repeat_last_n":128,"stop":["\n\n","END"]}"#,
    ))
    .unwrap();
    assert_eq!(p.temperature, Some(0.0));
    assert_eq!(p.top_p, Some(0.9));
    assert_eq!(p.top_k, Some(40));
    assert_eq!(p.seed, Some(42));
    assert_eq!(p.presence_penalty, Some(0.5));
    assert_eq!(p.frequency_penalty, Some(-0.25));
    assert_eq!(p.repeat_penalty, Some(1.1));
    assert_eq!(p.repeat_last_n, Some(128));
    assert_eq!(p.stop, vec!["\n\n".to_string(), "END".to_string()]);
}

#[test]
fn unknown_fields_are_ignored_not_rejected() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"user":"bob","response_format":{"type":"text"}}"#,
    ))
    .unwrap();
    assert_eq!(p, GenParams::default());
}

/// The values of `n`, `logprobs`, `top_logprobs` and `logit_bias` that ask for nothing
/// unsupported — one choice, no log probabilities, no bias, or `null` — are accepted.
#[test]
fn neutral_choice_and_logprob_fields_are_accepted() {
    for raw in [
        r#"{"model":"m","messages":[],"n":1,"logprobs":false,"top_logprobs":0,"logit_bias":{}}"#,
        r#"{"model":"m","messages":[],"n":null,"logprobs":null,"top_logprobs":null,
                "logit_bias":null,"min_p":null}"#,
    ] {
        let p = GenParams::from_request(&req(raw)).unwrap();
        assert_eq!(p, GenParams::default(), "{raw}");
    }
}

#[test]
fn min_p_and_logit_bias_parse() {
    let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"min_p":0.05,
                "logit_bias":{"50256":-100,"7":3.5,"12":100}}"#))
    .unwrap();
    assert_eq!(p.min_p, Some(0.05));
    assert_eq!(p.logit_bias, vec![(7, 3.5), (12, 100.0), (50256, -100.0)]);
}

/// `0` is a canonical id, and a whole-number float `n` / `top_logprobs` reads as that integer
/// (as OpenAI's own validation does): `n: 1.0` is one choice.
#[test]
fn zero_ids_and_whole_number_counts_are_accepted() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"n":1.0,"top_logprobs":0.0,"logit_bias":{"0":-1}}"#,
    ))
    .unwrap();
    assert_eq!(p.logit_bias, vec![(0, -1.0)]);
}

/// A `logit_bias` id is a token only below the routed model's vocabulary size.
#[test]
fn logit_bias_ids_are_checked_against_the_vocabulary() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"logit_bias":{"999":1,"3":-1}}"#,
    ))
    .unwrap();
    assert_eq!(p.check_vocab(1000), Ok(()));
    let e = p.check_vocab(999).unwrap_err();
    assert_eq!(e.param, "logit_bias");
    assert!(e.message.contains("999"), "{}", e.message);
}

#[test]
fn max_completion_tokens_is_preferred_alias() {
    let p =
        GenParams::from_request(&req(r#"{"model":"m","messages":[],"max_tokens":10}"#)).unwrap();
    assert_eq!(p.max_tokens, Some(10));
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"max_completion_tokens":20}"#,
    ))
    .unwrap();
    assert_eq!(p.max_tokens, Some(20));
    // Both present: the new name wins.
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"max_tokens":10,"max_completion_tokens":20}"#,
    ))
    .unwrap();
    assert_eq!(p.max_tokens, Some(20));
}

#[test]
fn logprobs_are_accepted_and_bounded() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":5}"#,
    ))
    .unwrap();
    assert!(p.logprobs);
    assert_eq!(p.top_logprobs, 5);

    // llama.cpp's default: logprobs on with no `top_logprobs` reports 20 alternatives.
    let p =
        GenParams::from_request(&req(r#"{"model":"m","messages":[],"logprobs":true}"#)).unwrap();
    assert!(p.logprobs);
    assert_eq!(p.top_logprobs, MAX_TOP_LOGPROBS);

    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":0}"#,
    ))
    .unwrap();
    assert!(p.logprobs);
    assert_eq!(p.top_logprobs, 0);
}

#[test]
fn stop_accepts_a_bare_string() {
    let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"stop":"\n"}"#)).unwrap();
    assert_eq!(p.stop, vec!["\n".to_string()]);
}

#[test]
fn empty_stop_strings_are_dropped() {
    // An empty stop would match at position 0 of every step — kill it at the door.
    let p = GenParams::from_request(&req(r#"{"model":"m","messages":[],"stop":["",""]}"#)).unwrap();
    assert!(p.stop.is_empty());
}

#[test]
fn invalid_values_are_param_errors_not_clamps() {
    for (raw, param) in [
        (
            r#"{"model":"m","messages":[],"temperature":-1}"#,
            "temperature",
        ),
        (
            r#"{"model":"m","messages":[],"temperature":3}"#,
            "temperature",
        ),
        (r#"{"model":"m","messages":[],"top_p":5}"#, "top_p"),
        (r#"{"model":"m","messages":[],"top_k":-2}"#, "top_k"),
        (r#"{"model":"m","messages":[],"top_k":2147483648}"#, "top_k"),
        (r#"{"model":"m","messages":[],"top_k":4294967296}"#, "top_k"),
        (
            r#"{"model":"m","messages":[],"presence_penalty":-3}"#,
            "presence_penalty",
        ),
        (
            r#"{"model":"m","messages":[],"frequency_penalty":9}"#,
            "frequency_penalty",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_penalty":0}"#,
            "repeat_penalty",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_penalty":1e-40}"#,
            "repeat_penalty",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_last_n":-1}"#,
            "repeat_last_n",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_last_n":1.5}"#,
            "repeat_last_n",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_last_n":"64"}"#,
            "repeat_last_n",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_last_n":2147483648}"#,
            "repeat_last_n",
        ),
        (
            r#"{"model":"m","messages":[],"repeat_last_n":18446744073709551615}"#,
            "repeat_last_n",
        ),
        (r#"{"model":"m","messages":[],"stop":[1,2]}"#, "stop"),
        (
            r#"{"model":"m","messages":[],"stop":["a","b","c","d","e"]}"#,
            "stop",
        ),
        (r#"{"model":"m","messages":[],"min_p":-0.1}"#, "min_p"),
        (r#"{"model":"m","messages":[],"min_p":1.5}"#, "min_p"),
        (
            r#"{"model":"m","messages":[],"logit_bias":[1]}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"a":1}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"-1":1}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"5":"x"}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"5":100.5}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"5":-101}}"#,
            "logit_bias",
        ),
        (r#"{"model":"m","messages":[],"n":2}"#, "n"),
        (r#"{"model":"m","messages":[],"n":0}"#, "n"),
        (
            r#"{"model":"m","messages":[],"top_logprobs":3}"#,
            "top_logprobs",
        ),
        (
            r#"{"model":"m","messages":[],"top_logprobs":-1}"#,
            "top_logprobs",
        ),
        // Only canonical decimal ids: each of these names token 5 a second way, and together
        // they would stack past the bias range on one token.
        (
            r#"{"model":"m","messages":[],"logit_bias":{"+5":-100}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"05":-100}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{" 5":-100}}"#,
            "logit_bias",
        ),
        (
            r#"{"model":"m","messages":[],"logit_bias":{"":-100}}"#,
            "logit_bias",
        ),
        // The same id twice, which a JSON object map would otherwise collapse to one.
        (
            r#"{"model":"m","messages":[],"logit_bias":{"5":-100,"5":-100}}"#,
            "logit_bias",
        ),
        (r#"{"model":"m","messages":[],"n":1.5}"#, "n"),
        (r#"{"model":"m","messages":[],"n":"1"}"#, "n"),
        (
            r#"{"model":"m","messages":[],"top_logprobs":0.5}"#,
            "top_logprobs",
        ),
        (
            r#"{"model":"m","messages":[],"top_logprobs":[]}"#,
            "top_logprobs",
        ),
        (
            r#"{"model":"m","messages":[],"logprobs":true,"top_logprobs":21}"#,
            "top_logprobs",
        ),
    ] {
        let e = GenParams::from_request(&req(raw)).unwrap_err();
        assert_eq!(e.param, param, "{raw}");
    }
}

#[tokio::test]
async fn bad_temperature_returns_openai_shaped_400() {
    let resp = test_router()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":-1}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "temperature");
}

/// Subnormal positive `repeat_penalty` values whose reciprocal `1.0 / p` overflows to infinity
/// are rejected as `400` naming `repeat_penalty` (matching llama.cpp), while normal positive
/// values like `0.5` and `1.1` pass.
#[tokio::test]
async fn subnormal_repeat_penalty_is_rejected_and_normal_values_pass() {
    let subnormal = f32::MIN_POSITIVE / 4.0;
    assert!(subnormal > 0.0 && subnormal.is_finite() && !(1.0_f32 / subnormal).is_finite());
    let mut r = req(r#"{"model":"m","messages":[]}"#);
    r.repeat_penalty = Some(subnormal);
    assert_eq!(
        GenParams::from_request(&r).unwrap_err().param,
        "repeat_penalty"
    );

    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("alpha"));
    for bad in ["1e-40", "1e-45"] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_penalty":{bad}}}"#
        );
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(v["error"]["param"], "repeat_penalty", "{body}");
    }
    for good in ["0.5", "1.1"] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_penalty":{good}}}"#
        );
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::OK, "{body}");
    }
}

/// Valid `repeat_last_n` values (`0`, `64`, `256`) reach the generator on
/// `/v1/chat/completions`, and invalid values (`-1`, `1.5`, `"64"`) answer `400` naming
/// `repeat_last_n`.
#[tokio::test]
async fn repeat_last_n_reaches_chat_generator_or_is_a_400() {
    #[derive(Default)]
    struct RepeatProbe(std::sync::Mutex<Vec<Option<usize>>>);
    impl ChatGenerator for RepeatProbe {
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
            _tool_choice: Option<&str>,
            params: &GenParams,
            _cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            self.0.lock().unwrap().push(params.repeat_last_n);
            on_delta(Delta::Content("ok".into()));
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 1,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    let probe = Arc::new(RepeatProbe::default());
    let router = router_for(probe.clone());
    for (raw, want) in [
        ("null", None),
        ("0", Some(0)),
        ("64", Some(64)),
        ("256", Some(256)),
    ] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_last_n":{raw}}}"#
        );
        let resp = post_chat(router.clone(), &body).await;
        assert_eq!(resp.status(), StatusCode::OK, "{body}");
        assert_eq!(
            probe.0.lock().unwrap().last().copied(),
            Some(want),
            "{body}"
        );
    }
    for bad in ["-1", "1.5", r#""64""#] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"repeat_last_n":{bad}}}"#
        );
        let resp = post_chat(router.clone(), &body).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(v["error"]["param"], "repeat_last_n", "{body}");
    }
}

// --- StopMatcher: the token-boundary case -------------------------------

/// Drive a matcher over a token sequence, returning (emitted text, hit).
fn run_stops(stops: &[&str], pieces: &[&str]) -> (String, bool) {
    let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
    let mut out = String::new();
    for p in pieces {
        out.push_str(&m.push(p));
        if m.hit() {
            break;
        }
    }
    if !m.hit() {
        out.push_str(&m.flush());
    }
    (out, m.hit())
}

#[test]
fn stop_within_one_token_fires_and_is_excluded() {
    let (out, hit) = run_stops(&["END"], &["hello ", "END", " more"]);
    assert!(hit);
    assert_eq!(out, "hello ");
}

#[test]
fn stop_split_across_two_tokens_still_fires() {
    // THE boundary case: "END" arrives as "E" + "ND". It must fire, and the partial "E" must
    // NEVER have been emitted.
    let (out, hit) = run_stops(&["END"], &["hello ", "E", "ND", " more"]);
    assert!(hit, "a stop split across tokens must fire");
    assert_eq!(out, "hello ", "no partial stop prefix may leak");
}

#[test]
fn stop_split_across_three_tokens_still_fires() {
    let (out, hit) = run_stops(&["<|done|>"], &["a", "<|", "do", "ne", "|>", "b"]);
    assert!(hit);
    assert_eq!(out, "a");
}

#[test]
fn double_newline_stop_split_across_tokens() {
    let (out, hit) = run_stops(&["\n\n"], &["line", "\n", "\n", "next"]);
    assert!(hit);
    assert_eq!(out, "line");
}

#[test]
fn stop_prefix_that_does_not_complete_is_eventually_emitted() {
    // "E" looked like the start of "END" but turned out to be "Every" — it must still be
    // delivered, exactly once, in order.
    let (out, hit) = run_stops(&["END"], &["E", "very", " day"]);
    assert!(!hit);
    assert_eq!(out, "Every day");
}

#[test]
fn held_prefix_is_flushed_at_end_of_generation() {
    // Generation ends while the matcher still holds a partial prefix -> flush must emit it.
    let (out, hit) = run_stops(&["END"], &["done E"]);
    assert!(!hit);
    assert_eq!(out, "done E");
}

#[test]
fn multiple_stops_take_the_earliest_match() {
    let (out, hit) = run_stops(&["World", "lo"], &["hel", "lo World"]);
    assert!(hit);
    assert_eq!(out, "hel");
}

#[test]
fn no_stops_is_a_passthrough() {
    let (out, hit) = run_stops(&[], &["a", "b", "c"]);
    assert!(!hit);
    assert_eq!(out, "abc");
    assert!(!StopMatcher::new(vec![]).is_active());
}

#[test]
fn multibyte_stop_split_mid_codepoint_is_safe() {
    // Pieces are always whole UTF-8, but a stop's own bytes may straddle them: "→END" arriving
    // as "→" + "END". Must fire without panicking on a char boundary.
    let (out, hit) = run_stops(&["→END"], &["x", "→", "END", "y"]);
    assert!(hit);
    assert_eq!(out, "x");
}

#[test]
fn nothing_is_emitted_after_a_hit() {
    let mut m = StopMatcher::new(vec!["END".into()]);
    assert_eq!(m.push("aEND"), "a");
    assert!(m.hit());
    assert_eq!(m.push("more"), "");
    assert_eq!(m.flush(), "");
}

// --- finish_reason ------------------------------------------------------

#[test]
fn finish_reason_strings() {
    assert_eq!(Finish::Stop.as_str(), "stop");
    assert_eq!(Finish::Length.as_str(), "length");
    assert_eq!(Finish::ToolCalls.as_str(), "tool_calls");
}

// --- flatten_content unit tests ----------------------------------------

#[test]
fn flatten_content_string_value() {
    let v = Some(serde_json::Value::String("hello world".into()));
    assert_eq!(flatten_content("user", &v).unwrap(), "hello world");
}

#[test]
fn flatten_content_array_joins_text_and_refusal_parts() {
    let v = Some(serde_json::json!([
        {"type": "text",    "text": "hello"},
        {"type": "refusal", "refusal": " world"}
    ]));
    assert_eq!(flatten_content("assistant", &v).unwrap(), "hello world");
    // `refusal` is an assistant-only part.
    let e = flatten_content("user", &v).unwrap_err();
    assert_eq!(e.param, "messages");
    assert!(e.message.contains("refusal"), "{}", e.message);
}

#[test]
fn flatten_content_refuses_a_part_that_is_not_text() {
    for kind in ["image_url", "input_audio", "file", "video"] {
        let v = Some(serde_json::json!([
            {"type": "text", "text": "hello"},
            {"type": kind, kind: {}}
        ]));
        let e = flatten_content("user", &v).unwrap_err();
        assert_eq!(e.param, "messages");
        assert!(e.message.contains(kind), "{}", e.message);
        assert!(e.message.contains("not supported yet"), "{}", e.message);
    }
    for bad in [
        serde_json::json!(["bare string"]),
        serde_json::json!([{"text": "no type"}]),
        serde_json::json!([{"type": "text"}]),
        serde_json::json!([{"type": "text", "text": 1}]),
    ] {
        assert_eq!(
            flatten_content("user", &Some(bad)).unwrap_err().param,
            "messages"
        );
    }
}

#[test]
fn flatten_content_none_gives_empty_string() {
    assert_eq!(flatten_content("user", &None).unwrap(), "");
}

#[test]
fn flatten_content_null_json_gives_empty_string() {
    // An assistant tool-call message legally has `content: null` — it must flatten to "" (not the
    // literal "null", which would inject a stray word into the prompt).
    assert_eq!(
        flatten_content("user", &Some(serde_json::Value::Null)).unwrap(),
        ""
    );
}

/// OpenAI's `content` is a string, an array of parts or null. Any other JSON type is refused
/// naming its type, never pasted into the prompt as JSON text; JSON text inside a string is
/// ordinary content.
#[test]
fn flatten_content_refuses_a_content_that_is_not_string_array_or_null() {
    use serde_json::json;
    for (v, kind) in [
        (json!(42), "number"),
        (json!(-1.5), "number"),
        (json!(true), "boolean"),
        (json!(false), "boolean"),
        (json!({"a": 1}), "object"),
    ] {
        let e = flatten_content("user", &Some(v)).unwrap_err();
        assert_eq!(e.param, "messages");
        assert!(e.message.contains(kind), "{}", e.message);
        assert!(e.message.contains("not supported yet"), "{}", e.message);
    }
    assert_eq!(
        flatten_content("user", &Some(json!(r#"{"a":1}"#))).unwrap(),
        r#"{"a":1}"#
    );
}

/// Over HTTP, on both the unary and the streaming path: an image part and a numeric content
/// are a `400` naming `messages`, before any generator work; a replayed assistant turn with
/// `content: null` and `tool_calls` still gets its reply.
#[tokio::test]
async fn unsupported_message_content_is_a_400_naming_messages() {
    let gen: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(Arc::new(AtomicU64::new(0))));
    let image = r#"[{"type":"text","text":"what is this"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]"#;
    for content in [image, "42", "true", r#"{"a":1}"#] {
        for stream in ["false", "true"] {
            let body = format!(
                r#"{{"model":"m","stream":{stream},"messages":[{{"role":"user","content":{content}}}]}}"#
            );
            let resp = post_chat(router_for(gen.clone()), &body).await;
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
    let resp = post_chat(router_for(gen), body).await;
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

// --- make_id uniqueness (audit finding 4) ------------------------------

#[test]
fn make_id_is_unique_across_rapid_calls() {
    // Two completions minted in the same millisecond (routine under --parallel N) must NOT
    // collide — the monotonic suffix guarantees it even when the ms component is identical.
    let n = 10_000;
    let ids: std::collections::HashSet<String> = (0..n).map(|_| make_id()).collect();
    assert_eq!(ids.len(), n, "make_id produced a collision");
}

// --- usage totals (audit finding 3) ------------------------------------

#[test]
fn usage_total_is_prompt_plus_completion() {
    // The real fix: total == prompt + completion, from real counts, not content.len()/4.
    let outcome = ChatOutcome {
        finish: Finish::Stop,
        prompt_tokens: 17,
        completion_tokens: 5,
        cached_tokens: 0,
    };
    let usage = UsageInfo::from_outcome(&outcome);
    assert_eq!(usage.total_tokens, 22);
    assert_eq!(
        usage.total_tokens,
        usage.prompt_tokens + usage.completion_tokens
    );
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

// --- tool_choice parsing (audit finding 6) -----------------------------

#[test]
fn tool_choice_string_passes_through() {
    assert_eq!(
        tool_choice_str(&serde_json::json!("required")).unwrap(),
        Some("required".to_string())
    );
    assert_eq!(
        tool_choice_str(&serde_json::json!("auto")).unwrap(),
        Some("auto".to_string())
    );
}

/// B22: a forced `tool_choice` the server cannot honour is a 400, not free text.
///
/// `OaiRenderer::tool_constraint` returns `None` as soon as `tools` is absent — without reading
/// `tool_choice` at all — and `run_chat` treats that as "generate normally". So every case
/// below used to produce ordinary assistant text while the client believed it had forced a
/// call.
#[test]
fn a_forced_tool_choice_needs_tools_that_can_satisfy_it() {
    let tools = serde_json::json!([{"function": {"name": "bash"}}]);

    // Rejected: nothing to call.
    for choice in ["required", "bash"] {
        assert!(
            validate_tool_choice(Some(choice), None).is_err(),
            "{choice:?} with no tools must 400"
        );
        assert!(
            validate_tool_choice(Some(choice), Some(&serde_json::json!([]))).is_err(),
            "{choice:?} with an empty tools array must 400"
        );
    }
    // Rejected: names no tool that was offered. This is the case that built `{"anyOf": []}`.
    assert!(validate_tool_choice(Some("bogus"), Some(&tools)).is_err());

    // Accepted: policies that are satisfiable without tools, and a name that is present.
    assert!(validate_tool_choice(Some("auto"), None).is_ok());
    assert!(
        validate_tool_choice(Some("none"), None).is_ok(),
        "`none` asks for no tool call, which needs no tools"
    );
    assert!(validate_tool_choice(None, None).is_ok());
    assert!(validate_tool_choice(Some("required"), Some(&tools)).is_ok());
    assert!(validate_tool_choice(Some("bash"), Some(&tools)).is_ok());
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

#[test]
fn tool_choice_named_function_forces_that_tool() {
    let v = serde_json::json!({"type":"function","function":{"name":"bash"}});
    assert_eq!(tool_choice_str(&v).unwrap(), Some("bash".to_string()));
}

#[test]
fn tool_choice_object_without_name_is_an_error_not_auto() {
    // The bug: a forced-tool object lacking function.name silently downgraded to "auto". It must
    // now be a 400 (ParamError), distinguishable from ABSENT (which the caller maps to None).
    let v = serde_json::json!({"type":"function","function":{}});
    let e = tool_choice_str(&v).unwrap_err();
    assert_eq!(e.param, "tool_choice");
    let v = serde_json::json!({"type":"function"});
    assert!(tool_choice_str(&v).is_err());
}

#[test]
fn tool_choice_wrong_shape_is_an_error() {
    assert!(tool_choice_str(&serde_json::json!(42)).is_err());
    assert!(tool_choice_str(&serde_json::json!(["auto"])).is_err());
}

#[test]
fn empty_function_name_is_rejected_in_tools_and_tool_choice() {
    let tools = serde_json::json!([{"type": "function", "function": {"name": ""}}]);
    let err = validate_tools(Some(&tools)).unwrap_err();
    assert_eq!(err.param, "tools");

    let choice = serde_json::json!({"type": "function", "function": {"name": ""}});
    let err = tool_choice_str(&choice).unwrap_err();
    assert_eq!(err.param, "tool_choice");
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

#[test]
fn top_k_accepts_i32_max_and_rejects_above() {
    let ok = GenParams::from_request(&req(r#"{"model":"m","messages":[],"top_k":2147483647}"#))
        .expect("i32::MAX top_k should be accepted");
    assert_eq!(ok.top_k, Some(i32::MAX as usize));

    let err = GenParams::from_request(&req(&format!(
        r#"{{"model":"m","messages":[],"top_k":{}}}"#,
        (i32::MAX as i64) + 1
    )))
    .unwrap_err();
    assert_eq!(err.param, "top_k");
}

// --- max_tokens clamp (audit finding 5) --------------------------------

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

// --- optional bearer auth (audit finding 5) ----------------------------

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

// --- the `serve.*` knobs, driven through a `Config` (R7: never the environment) ------

/// `serve.api_keys` decides whether auth is on, and empty entries still mean OFF — the grammar
/// `INFR_API_KEYS=` has always had. Getting this backwards would turn an empty key into a
/// credential every request has to guess, so it is asserted explicitly.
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

/// `serve.max_tokens_cap` feeds the clamp, and a non-positive value falls back to the shipped
/// default rather than clamping every request to zero.
#[test]
fn max_tokens_cap_reads_the_config_and_rejects_non_positive() {
    let mut cfg = Config::default();
    assert_eq!(max_tokens_cap(&cfg), DEFAULT_MAX_TOKENS_CAP);

    cfg.serve.max_tokens_cap = 4096;
    assert_eq!(max_tokens_cap(&cfg), 4096);
    assert_eq!(
        clamp_max_tokens(Some(10_000), max_tokens_cap(&cfg)),
        Some(4096)
    );

    cfg.serve.max_tokens_cap = 0;
    assert_eq!(max_tokens_cap(&cfg), DEFAULT_MAX_TOKENS_CAP);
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

/// A generator that never stops on its own: it emits one delta and then polls `cancel` until
/// something latches it — exactly the shape of a real decode loop, and the only way to test
/// that the deadline reaches the abort mechanism rather than just abandoning the join. Returns
/// `Finish::Stop`, because that is what a real generator reports when it is aborted: it cannot
/// tell WHY the flag was set, which is why the handler has to relabel.
struct LoopGen;
impl ChatGenerator for LoopGen {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        while !cancel.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 3,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }
}

/// One entry hosting `gen`, routed as `"m"` — the handler-level fixture the deadline tests
/// need, since `non_streaming`/`streaming` take a `ModelEntry` and a deadline directly (the
/// knob is in whole SECONDS, so driving these through the router could not stay sub-second).
fn deadline_entry(generator: Arc<dyn ChatGenerator>) -> ModelEntry {
    AppState::new(generator, "m", 1, Arc::new(Config::default())).route("m")
}

/// The per-request context the two generation paths take, with a fresh (undrained) stats sink —
/// the handler builds this from the request; a test that calls `streaming`/`non_streaming`
/// directly has to build its own.
fn test_ctx(deadline: Option<Duration>, stream: bool) -> ReqCtx {
    ReqCtx {
        id: next_req_id(),
        cid: "cid".into(),
        model_id: "m".into(),
        created: 0,
        deadline: deadline.and_then(RequestDeadline::arm),
        keep_alive: None,
        stream,
        include_usage: false,
        stats: Arc::default(),
    }
}

fn user_msg() -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: "hi".into(),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }]
}

async fn body_json(resp: Response) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

/// The non-streaming deadline: it fires, the client still gets what was generated, and the
/// finish reason is `length` — NOT a 500, and not the `stop` the generator itself reported.
#[tokio::test]
async fn non_streaming_deadline_returns_partial_content_as_length() {
    let started = std::time::Instant::now();
    let resp = non_streaming(
        deadline_entry(Arc::new(LoopGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_millis(150)), false),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK, "a deadline is not a failure");
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(
        v["choices"][0]["message"]["content"], "partial",
        "the partial completion must survive the deadline"
    );
    // The handler kept awaiting the join after latching the abort, so by the time it answered
    // the blocking task had really ended — and with it, its slot permit.
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the deadline did not stop the generator"
    );
}

/// The permit is genuinely back: the entry admits `--parallel 1` at a time, so a SECOND request
/// on the same entry can only be served if the first one's blocking task actually ended. If the
/// deadline had merely timed out the join and left the task running, this would hang.
#[tokio::test]
async fn deadline_frees_the_slot_for_the_next_request() {
    let entry = deadline_entry(Arc::new(LoopGen));
    for _ in 0..2 {
        let resp = non_streaming(
            entry.clone(),
            None,
            user_msg(),
            None,
            None,
            GenParams::default(),
            test_ctx(Some(Duration::from_millis(100)), false),
        )
        .await;
        assert_eq!(
            body_json(resp).await["choices"][0]["finish_reason"],
            "length"
        );
    }
    assert_eq!(
        entry.slots.available_permits(),
        1,
        "the slot must be back after a deadline hit"
    );
}

/// A request that finishes well inside its deadline is untouched: real content, the
/// generator's OWN finish reason, and no relabelling.
#[tokio::test]
async fn generation_inside_the_deadline_is_untouched() {
    let resp = non_streaming(
        deadline_entry(Arc::new(EchoGen("alpha"))),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_secs(30)), false),
    )
    .await;
    let v = body_json(resp).await;
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    assert_eq!(v["choices"][0]["message"]["content"], "from:alpha");
}

/// The streaming deadline: the deltas already sent are kept, the finish chunk says `length`,
/// and `[DONE]` still closes the stream.
#[tokio::test]
async fn streaming_deadline_finishes_with_length() {
    let resp = streaming(
        deadline_entry(Arc::new(LoopGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        test_ctx(Some(Duration::from_millis(150)), true),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains("partial"), "partial content lost: {text}");
    assert!(
        text.contains("\"finish_reason\":\"length\""),
        "a deadline hit must finish as `length`: {text}"
    );
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "the generator's `stop` must not reach the wire: {text}"
    );
    assert!(text.contains("[DONE]"), "sentinel missing: {text}");
}

/// The watchdog must not outlive its request. Dropping the "generation finished" sender — which
/// is what the blocking task does when it returns, or unwinds — has to end the timer task, or a
/// long-lived server accumulates one sleeping task per request. Asserted by waiting PAST the
/// deadline and finding the flags still clear.
#[tokio::test]
async fn dropping_the_done_signal_disarms_the_watchdog() {
    /// How long the watchdog under test waits before it fires.
    const WATCHDOG_DEADLINE: Duration = Duration::from_millis(50);
    /// How long the test sleeps after arming a watchdog before reading its flags; a multiple of
    /// the deadline so a watchdog left armed has time to fire.
    const WATCHDOG_WAIT: Duration = WATCHDOG_DEADLINE.saturating_mul(4);
    /// The most the test gives an armed watchdog to latch its flags, however loaded the host.
    const WATCHDOG_LATCH_LIMIT: Duration = Duration::from_secs(5);

    let cancel = Arc::new(AtomicBool::new(false));
    let hit = Arc::new(AtomicBool::new(false));
    let done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), hit.clone());
    drop(done_tx); // the generation finished first
    tokio::time::sleep(WATCHDOG_WAIT).await;
    // Let a watchdog that was wrongly left armed run, as in the second half.
    tokio::task::yield_now().await;
    assert!(
        !cancel.load(Ordering::Relaxed) && !hit.load(Ordering::Relaxed),
        "a disarmed watchdog must never fire (cancel={}, hit={})",
        cancel.load(Ordering::Relaxed),
        hit.load(Ordering::Relaxed)
    );

    // …and one that is NOT disarmed does fire, on both flags (so the finish reason can tell a
    // deadline apart from a client disconnect, which latches only `cancel`). The flags are
    // polled rather than read once: the runtime can fire the test's timer and the watchdog's in
    // the same park and poll the test body first, before the watchdog has stored anything.
    let cancel = Arc::new(AtomicBool::new(false));
    let hit = Arc::new(AtomicBool::new(false));
    let _done_tx = arm_deadline(WATCHDOG_DEADLINE, cancel.clone(), hit.clone());
    tokio::time::sleep(WATCHDOG_WAIT).await;
    let give_up = tokio::time::Instant::now() + WATCHDOG_LATCH_LIMIT;
    while !(cancel.load(Ordering::Relaxed) && hit.load(Ordering::Relaxed))
        && tokio::time::Instant::now() < give_up
    {
        tokio::task::yield_now().await;
    }
    assert!(
        cancel.load(Ordering::Relaxed) && hit.load(Ordering::Relaxed),
        "an armed watchdog must latch both flags (cancel={}, hit={})",
        cancel.load(Ordering::Relaxed),
        hit.load(Ordering::Relaxed)
    );
}

/// A request queued behind an occupied slot times out once `request_timeout_secs` expires
/// instead of waiting indefinitely, returning `504 Gateway Timeout`, folding a failure, and
/// leaving the `queued`/`active` gauges at zero — on both unary and streaming paths.
#[tokio::test]
async fn queued_request_times_out_while_waiting_for_a_slot() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let _held = entry.slots.clone().acquire_owned().await.unwrap();

    for stream in [false, true] {
        let stats: Arc<ServeStats> = Arc::default();
        let ctx = ReqCtx {
            stats: stats.clone(),
            ..test_ctx(Some(Duration::from_millis(50)), stream)
        };
        let fut = async {
            if stream {
                streaming(
                    entry.clone(),
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            } else {
                non_streaming(
                    entry.clone(),
                    None,
                    user_msg(),
                    None,
                    None,
                    GenParams::default(),
                    ctx,
                )
                .await
            }
        };
        let resp = tokio::time::timeout(Duration::from_secs(2), fut)
            .await
            .expect("queued request must time out instead of waiting forever");
        assert_eq!(
            resp.status(),
            StatusCode::GATEWAY_TIMEOUT,
            "stream={stream}"
        );
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "server_error", "stream={stream}");
        assert_eq!(stats.queued.load(Ordering::Relaxed), 0);
        assert_eq!(stats.active.load(Ordering::Relaxed), 0);
        let win = stats.drain(Duration::from_secs(1));
        assert_eq!((win.completed, win.failed), (1, 1), "stream={stream}");
    }
}

/// Waiting to prepare shares the same per-request deadline: a request stuck behind an occupied
/// preparation permit returns `504 Gateway Timeout` and folds a failure.
#[tokio::test]
async fn queued_request_times_out_while_waiting_to_prepare() {
    let entry = deadline_entry(Arc::new(EchoGen("alpha")));
    let _held = entry.prepares.clone().acquire_owned().await.unwrap();
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        stats: stats.clone(),
        ..test_ctx(Some(Duration::from_millis(50)), false)
    };
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        prepare_bounded(&entry, &ctx, || 42usize),
    )
    .await
    .expect("prepare wait must respect the deadline");
    let resp = *res.unwrap_err();
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);
    let win = stats.drain(Duration::from_secs(1));
    assert_eq!((win.completed, win.failed), (1, 1));
}

/// Time spent queued for a slot counts against the generation deadline: holding the slot for
/// 350 ms of a 700 ms deadline leaves only ~350 ms for generation, never a fresh 700 ms.
#[tokio::test]
async fn queue_wait_counts_against_the_generation_deadline() {
    struct TimedLoopGen(Arc<std::sync::Mutex<Option<Duration>>>);
    impl ChatGenerator for TimedLoopGen {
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
            _: Option<&str>,
            _: &GenParams,
            cancel: &Arc<AtomicBool>,
            on_delta: &mut dyn FnMut(Delta),
        ) -> anyhow::Result<ChatOutcome> {
            let start = Instant::now();
            on_delta(Delta::Content("partial".into()));
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(2));
            }
            *self.0.lock().unwrap() = Some(start.elapsed());
            Ok(ChatOutcome {
                finish: Finish::Stop,
                prompt_tokens: 3,
                completion_tokens: 1,
                cached_tokens: 0,
            })
        }
    }

    for stream in [false, true] {
        let gen_dur = Arc::new(std::sync::Mutex::new(None));
        let entry = deadline_entry(Arc::new(TimedLoopGen(gen_dur.clone())));
        let held = entry.slots.clone().acquire_owned().await.unwrap();
        let releaser = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(350)).await;
            drop(held);
        });
        let ctx = test_ctx(Some(Duration::from_millis(700)), stream);
        let resp = if stream {
            streaming(
                entry,
                None,
                user_msg(),
                None,
                None,
                GenParams::default(),
                ctx,
            )
            .await
        } else {
            non_streaming(
                entry,
                None,
                user_msg(),
                None,
                None,
                GenParams::default(),
                ctx,
            )
            .await
        };
        releaser.await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "stream={stream}");
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            text.contains("\"finish_reason\":\"length\""),
            "stream={stream}: {text}"
        );
        let ran_for = gen_dur.lock().unwrap().expect("generation ran");
        assert!(
            ran_for < Duration::from_millis(550),
            "stream={stream}: generation ran for {ran_for:?}, expected queue wait to be deducted from 700 ms budget"
        );
    }
}

// --- finish-reason mapping: Err is an error frame, never `stop` (finding 1) ---

/// A generator whose `chat` fails mid-stream. The streaming path must NOT relabel this as a
/// clean `stop`; it must emit a terminal error frame, then `[DONE]`.
struct FailGen;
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        anyhow::bail!("boom mid-stream")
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
        text.contains("boom mid-stream"),
        "error message lost: {text}"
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
        _tool_choice: Option<&str>,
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
    let gen: Arc<dyn ChatGenerator> = Arc::new(RefusingGen);
    let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    let resp = post_chat(router_for(gen.clone()), &format!("{{{base}}}")).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "min_p");
    let resp = post_chat(router_for(gen), &format!(r#"{{{base},"stream":true}}"#)).await;
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(text.contains(r#""param":"min_p""#), "{text}");
    assert!(text.contains("invalid_request_error"), "{text}");
}

/// A generator whose `chat` PANICS mid-stream, which is not the same as returning `Err`: the
/// unwind skips every arm of the `match res` below it, so before B23 the only thing that ran
/// was `DoneGuard`'s `[DONE]`.
struct PanicGen;
impl ChatGenerator for PanicGen {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        on_delta(Delta::Content("partial".into()));
        panic!("boom: generator panicked mid-stream")
    }
}

/// B23: a panicking generator must terminate the stream like a FAILURE, not like a success.
///
/// The bug this pins is one of omission, so assert on what was missing: an error frame, and a
/// `failed` count. Both were absent while `[DONE]` was present, which is precisely what made a
/// panic indistinguishable from a short completion on the wire.
#[tokio::test]
async fn streaming_panic_is_reported_as_a_failure() {
    let g: Arc<dyn ChatGenerator> = Arc::new(PanicGen);
    let state = AppState::new(g, "m", 1, Arc::new(Config::default()));
    let stats = state.stats.clone();
    let router = build_router(state);
    // The panic is expected and its message lands in this test's captured output. No
    // `set_hook` to hide it: the hook is process-global and would also swallow the backtrace
    // of any test panicking on another thread meanwhile.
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
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(bytes.to_vec()).unwrap();

    assert!(
        text.contains("\"error\""),
        "a panicking generator must still put a terminal error frame on the wire: {text}"
    );
    assert!(text.contains("[DONE]"), "sentinel missing: {text}");
    assert!(
        !text.contains("\"finish_reason\":\"stop\""),
        "a panic must never look like a clean stop: {text}"
    );

    let w = stats.drain(Duration::from_secs(1));
    assert_eq!(w.failed, 1, "the panic must be counted as a failure");
    assert_eq!(
        w.completed, 1,
        "a failure is still a completed request for the interval line"
    );
    // The slot is released by the blocking task's unwind, which can land after the last
    // stream frame reaches this task; poll the gauge instead of racing it. A panic still has
    // to release it, so a gauge that never reaches zero fails the test.
    let wait = Duration::from_secs(2);
    let deadline = tokio::time::Instant::now() + wait;
    let mut active = stats.active.load(Ordering::Relaxed);
    while active != 0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the slot gauge must be released by the unwind (active = {active} after {wait:?})"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        active = stats.active.load(Ordering::Relaxed);
    }
}

/// The abort-on-disconnect decision, unit-tested without a socket: when the SSE `send` returns
/// Err (receiver dropped), the callback must latch the per-request cancel flag. Full
/// disconnect→GPU-slot-release is integration-only (needs a live generator + real client drop).
#[test]
fn send_failure_latches_the_cancel_flag() {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel = AtomicBool::new(false);
    drop(rx); // simulate the client disconnecting: the receiver is gone.
    if tx.send(Ok(Event::default().data("x"))).is_err() {
        cancel.store(true, Ordering::Relaxed);
    }
    assert!(
        cancel.load(Ordering::Relaxed),
        "a failed send must latch the abort flag so the decode loop stops"
    );
}

// --- request / throughput logging (B10) ---------------------------------

/// A finished request, spelled out so a test can fold one in without running a generator.
///
/// Defaults to "all of its deltas are in window 0, which is still open" — the ordinary case
/// where no drain intervened. [`rec_in_window`] is for the case that does.
fn rec(prompt: u32, gen: u32, deltas: u64) -> ReqRecord {
    rec_in_window(prompt, gen, deltas, 0, deltas)
}

/// A finished request whose deltas landed in a specific stats window — the B24 shape.
fn rec_in_window(
    prompt: u32,
    gen: u32,
    deltas: u64,
    window: u64,
    deltas_in_window: u64,
) -> ReqRecord {
    ReqRecord {
        prompt_tokens: prompt,
        gen_tokens: gen,
        deltas,
        window,
        deltas_in_window,
        prefill: Duration::from_millis(100),
        decode: Duration::from_millis(400),
        total: Duration::from_millis(500),
        finish: Finish::Stop,
    }
}

/// **The whole point of the periodic line.** Its numbers must describe the INTERVAL, so a drain
/// has to leave the counters at zero — a cumulative counter would turn every rate into an
/// average-since-boot, which looks plausible and is useless.
///
/// Asserted by three consecutive intervals of the SAME wall length with DIFFERENT work in them:
/// busy, half as busy, idle. Per-interval, the rates must go 10 → 5 → 0. Cumulative, they would
/// go 10 → 15 → 15 (or 10 → 7.5 → 5 as an average), i.e. they could never fall — which is the
/// exact failure this pins.
#[test]
fn stats_windows_cover_the_interval_and_never_accumulate() {
    let stats = ServeStats::default();
    let window = Duration::from_secs(2);

    for _ in 0..20 {
        stats.bump_gen(1);
    }
    stats.fold_completion(&rec(100, 20, 20));
    let busy = stats.drain(window);
    assert_eq!(
        (busy.prompt_tokens, busy.gen_tokens, busy.completed),
        (100, 20, 1)
    );
    assert!((busy.decode_tps() - 10.0).abs() < 1e-9, "{busy:?}");
    assert!((busy.prefill_tps() - 50.0).abs() < 1e-9, "{busy:?}");

    for _ in 0..10 {
        stats.bump_gen(1);
    }
    stats.fold_completion(&rec(20, 10, 10));
    let quieter = stats.drain(window);
    assert_eq!((quieter.prompt_tokens, quieter.gen_tokens), (20, 10));
    assert!(
        (quieter.decode_tps() - 5.0).abs() < 1e-9,
        "the second interval must report only ITS OWN 10 tokens: {quieter:?}"
    );
    assert!(
        quieter.decode_tps() < busy.decode_tps() && quieter.prefill_tps() < busy.prefill_tps(),
        "half the work in the same wall time must report a LOWER rate: {busy:?} then {quieter:?}"
    );

    let idle = stats.drain(window);
    assert_eq!(
        (idle.gen_tokens, idle.prompt_tokens, idle.completed),
        (0, 0, 0)
    );
    assert_eq!(idle.decode_tps(), 0.0);
    assert!(
        !idle.has_activity(),
        "an interval with nothing in it must emit no line: {idle:?}"
    );
}

/// The live per-delta count is an ESTIMATE (a delta is a text piece, not necessarily a token);
/// `ChatOutcome` is authoritative. Whichever way they disagree, the interval total must end up
/// on the authoritative number.
#[test]
fn the_live_delta_count_is_reconciled_against_the_real_token_count() {
    // Generator emitted 3 pieces but really decoded 5 tokens.
    let under = ServeStats::default();
    for _ in 0..3 {
        under.bump_gen(1);
    }
    under.fold_completion(&rec(1, 5, 3));
    assert_eq!(under.drain(Duration::from_secs(1)).gen_tokens, 5);

    // …and the other way: 6 pieces for 4 tokens.
    let over = ServeStats::default();
    for _ in 0..6 {
        over.bump_gen(1);
    }
    over.fold_completion(&rec(1, 4, 6));
    assert_eq!(over.drain(Duration::from_secs(1)).gen_tokens, 4);
}

/// B24: a correction must never be paid for out of a DIFFERENT request's interval.
///
/// The reconciliation above only works because nothing drains between the deltas and the
/// completion. When a reporter tick lands in that gap the deltas have already been published,
/// and the retraction used to come out of whatever was generating next.
#[test]
fn a_correction_never_retracts_another_requests_tokens() {
    let s = ServeStats::default();

    // Request A emits two deltas, and the reporter ticks before A finishes.
    let mut a = ReqTally::new();
    a.on_text_delta(&s);
    a.on_text_delta(&s);
    let w1 = s.drain(Duration::from_secs(1));
    assert_eq!(w1.gen_tokens, 2, "the open window had A's two deltas");

    // Request B is now generating and puts three real tokens into the new window.
    let mut b = ReqTally::new();
    for _ in 0..3 {
        b.on_text_delta(&s);
    }

    // A completes: it really produced ONE token, so its live estimate was 1 too high. That
    // overcount is in a window that has already been reported and cannot be taken back.
    s.fold_completion(&a.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
        },
        Finish::Stop,
    ));

    let w2 = s.drain(Duration::from_secs(1));
    assert_eq!(
        w2.gen_tokens, 3,
        "B's three tokens must survive A's correction — the −1 belongs to a closed window"
    );
}

/// The other half of B24: while the window is still open, a correction DOES apply — clamped to
/// this request's own contribution, so it can never dig into tokens it did not put there.
#[test]
fn a_correction_applies_within_the_open_window_and_is_clamped_to_its_own_deltas() {
    let s = ServeStats::default();
    let mut a = ReqTally::new();
    for _ in 0..4 {
        a.on_text_delta(&s);
    }
    // No drain: A's deltas are still in the open window, so its −2 lands.
    s.fold_completion(&a.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 2,
            cached_tokens: 0,
        },
        Finish::Stop,
    ));
    assert_eq!(s.drain(Duration::from_secs(1)).gen_tokens, 2);

    // A request claiming FEWER tokens than it has deltas in this window can still only retract
    // what it contributed: 1 delta here, so a −3 becomes −1 and the other request keeps its 5.
    let s = ServeStats::default();
    let mut c = ReqTally::new();
    c.on_text_delta(&s);
    for _ in 0..5 {
        s.bump_gen(1); // another request's tokens, same window
    }
    let mut r = c.finish(
        ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
        },
        Finish::Stop,
    );
    r.deltas = 4; // pretend 4 deltas were seen, only 1 of them in this window
    s.fold_completion(&r);
    assert_eq!(
        s.drain(Duration::from_secs(1)).gen_tokens,
        5,
        "the retraction is capped at this request's own contribution to the window"
    );
}

/// Activity-only, and what counts as activity. A request that is mid-generation has produced no
/// completed tokens yet, but the server is plainly busy — so `active`/`queued` alone must be
/// enough to emit a line, or a single long generation would log nothing until it ended. An
/// interval with none of it emits nothing: there is no idle heartbeat, by decision.
#[test]
fn in_flight_requests_are_activity_and_an_empty_interval_is_not() {
    let stats = Arc::new(ServeStats::default());
    let w = Duration::from_secs(1);
    assert!(!stats.drain(w).has_activity(), "idle must be silent");

    let generating = ActiveGuard::new(stats.clone());
    assert!(
        stats.drain(w).has_activity(),
        "a generation in flight is activity even before it yields a token"
    );
    drop(generating);
    assert!(!stats.drain(w).has_activity());

    let waiting = QueuedGuard::new(stats.clone());
    assert!(
        stats.drain(w).has_activity(),
        "a request queued for a slot is activity"
    );
    drop(waiting);
    assert!(!stats.drain(w).has_activity());
}

/// The gauges are RAII, so the interesting case is the abnormal exit: a guard dropped while
/// unwinding must still put the gauge back, or one panicking request leaves the server looking
/// permanently busy.
#[test]
fn the_active_gauge_is_released_by_an_unwinding_panic() {
    let stats = Arc::new(ServeStats::default());
    let inner = stats.clone();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _active = ActiveGuard::new(inner);
        panic!("decode closure blew up");
    }));
    assert!(caught.is_err(), "the panic must have happened");
    assert_eq!(stats.active.load(Ordering::Relaxed), 0);
}

/// `serve.stats_interval_secs`: 5 s by default, `0` switches the periodic line OFF.
#[test]
fn stats_interval_defaults_to_five_seconds_and_zero_disables_it() {
    let mut cfg = Config::default();
    assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(5)));
    cfg.serve.stats_interval_secs = 0;
    assert_eq!(stats_interval(&cfg), None, "0 => no periodic line at all");
    cfg.serve.stats_interval_secs = 30;
    assert_eq!(stats_interval(&cfg), Some(Duration::from_secs(30)));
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
    let held = state.models[0].slots.clone().acquire_owned().await.unwrap();
    assert_eq!(state.slot_occupancy(), (1, 4));
    let held2 = state.models[1].slots.clone().acquire_owned().await.unwrap();
    assert_eq!(state.slot_occupancy(), (2, 4));
    drop(held);
    drop(held2);
    assert_eq!(state.slot_occupancy(), (0, 4));
}

/// Request ids are a monotonic counter, NOT a clock reading: two requests admitted in the same
/// millisecond must still be tellable apart in the log.
#[test]
fn request_ids_are_monotonic_and_distinct() {
    // STRICTLY increasing rather than dense: the counter is process-wide and the rest of the
    // suite is minting ids from other threads at the same time, so the gaps are the mechanism
    // working, not a failure. What must hold is that no id is ever reissued or reused.
    let ids: Vec<u64> = (0..1000).map(|_| next_req_id()).collect();
    assert!(
        ids.windows(2).all(|w| w[1] > w[0]),
        "ids must increase monotonically"
    );
    let unique: std::collections::HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "ids must never repeat");
}

/// End to end through the real non-streaming path: the request's tallies reach the shared
/// counters exactly once, with the generator's OWN token counts — `EchoGen` sends one delta but
/// reports two completion tokens, so this also proves the reconciliation runs on the live path
/// and not only in its unit test.
#[tokio::test]
async fn a_served_request_folds_its_counts_into_the_window() {
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        stats: stats.clone(),
        ..test_ctx(None, false)
    };
    let resp = non_streaming(
        deadline_entry(Arc::new(EchoGen("alpha"))),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let w = stats.drain(Duration::from_secs(1));
    assert_eq!(
        (w.prompt_tokens, w.gen_tokens, w.completed, w.failed),
        (3, 2, 1, 0),
        "EchoGen reports prompt_tokens=3, completion_tokens=2 for one request: {w:?}"
    );
    assert_eq!(
        (w.active, w.queued),
        (0, 0),
        "both gauges must be back at zero once the request is answered"
    );
}

/// A failed generation is still a completed request, and it is counted as a FAILURE — a server
/// erroring on everything must not look idle.
#[tokio::test]
async fn a_failed_request_is_counted_as_a_failure() {
    let stats: Arc<ServeStats> = Arc::default();
    let ctx = ReqCtx {
        stats: stats.clone(),
        ..test_ctx(None, false)
    };
    let resp = non_streaming(
        deadline_entry(Arc::new(FailGen)),
        None,
        user_msg(),
        None,
        None,
        GenParams::default(),
        ctx,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let w = stats.drain(Duration::from_secs(1));
    assert_eq!((w.completed, w.failed), (1, 1), "{w:?}");
    assert!(
        w.has_activity(),
        "an interval of failures is not an idle one"
    );
}

// --- wire contract: usage, context length, body rejections, hang-ups ----

/// POST `body` to the chat route of `router` with a JSON content type.
async fn post_chat(router: Router, body: &str) -> Response {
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
struct VocabCountingGen(Arc<AtomicU64>);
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
        _tool_choice: Option<&str>,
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
        })
    }
}

/// The vocabulary size is asked for only when a request carries a `logit_bias` to check: a
/// request without one must not pay for it.
#[tokio::test]
async fn the_vocab_size_is_read_only_for_a_logit_bias() {
    let calls = Arc::new(AtomicU64::new(0));
    let gen: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(calls.clone()));
    let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    for extra in ["", r#","logit_bias":{}"#, r#","logit_bias":null"#] {
        let resp = post_chat(router_for(gen.clone()), &format!("{{{base}{extra}}}")).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0, "asked without a bias");
    let body = format!(r#"{{{base},"logit_bias":{{"3":-100}}}}"#);
    let resp = post_chat(router_for(gen), &body).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "the bias was not checked");
}

/// The new request checks answer an OpenAI-shaped 400 naming the parameter, on a streaming
/// request as well — the `logit_bias` vocabulary check included, which needs the routed
/// generator — and the neutral values still get a reply.
#[tokio::test]
async fn unsupported_and_invalid_sampling_fields_are_400s() {
    let gen: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
    let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    let vocab = TEST_VOCAB;
    for stream in [false, true] {
        for (extra, param) in [
            (r#""n":2"#.to_string(), "n"),
            (r#""logprobs":true"#.to_string(), "logprobs"),
            (r#""top_logprobs":2"#.to_string(), "top_logprobs"),
            (r#""min_p":2"#.to_string(), "min_p"),
            (r#""logit_bias":{"1":-150}"#.to_string(), "logit_bias"),
            (format!(r#""logit_bias":{{"{vocab}":-100}}"#), "logit_bias"),
            (
                r#""logit_bias":{"5":-100,"+5":-100}"#.to_string(),
                "logit_bias",
            ),
            (r#""n":"2""#.to_string(), "n"),
            (r#""top_logprobs":1.5"#.to_string(), "top_logprobs"),
        ] {
            let body = format!(r#"{{{base},"stream":{stream},{extra}}}"#);
            let resp = post_chat(router_for(gen.clone()), &body).await;
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{body}");
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}");
            assert_eq!(v["error"]["param"], param, "{body}");
        }
    }
    let last = vocab - 1;
    let body = format!(
        r#"{{{base},"n":1.0,"logprobs":false,"top_logprobs":0,"min_p":0.1,
                "logit_bias":{{"{last}":-100}}}}"#
    );
    let resp = post_chat(router_for(gen), &body).await;
    assert_eq!(resp.status(), StatusCode::OK, "{body}");
}

fn router_for(generator: Arc<dyn ChatGenerator>) -> Router {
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
        _tool_choice: Option<&str>,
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
        })
    }
}

/// Each API key is its own tenant when `serve.prefix_cache_per_key` is on, on the chat and the
/// completions route alike: the same key is the same tenant every time, two keys are two, and
/// the tenant is a position, never the token. With the setting off every request is untenanted,
/// whichever key it carries, so the one shared cache is what it always was.
#[tokio::test]
async fn the_tenant_follows_the_key_only_when_the_cache_is_partitioned() {
    let route = |uri: &str, key: &str| {
        let body = match uri {
            "/v1/chat/completions" => {
                r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#
            }
            _ => r#"{"model":"m","prompt":"hi"}"#,
        };
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .header("authorization", format!("Bearer {key}"))
            .body(Body::from(body))
            .unwrap()
    };
    for (per_key, want) in [
        (true, [Some(0), Some(1), Some(0), Some(1)]),
        (false, [None; 4]),
    ] {
        let rec = Arc::new(TenantRecorder(Default::default()));
        let mut cfg = Config::default();
        cfg.serve.api_keys = Some(vec!["alpha".into(), "beta".into()]);
        cfg.serve.prefix_cache_per_key = per_key;
        let router = build_router(AppState::new(rec.clone(), "m", 1, Arc::new(cfg)));
        for (uri, key) in [
            ("/v1/chat/completions", "alpha"),
            ("/v1/chat/completions", "beta"),
            ("/v1/completions", "alpha"),
            ("/v1/completions", "beta"),
        ] {
            let resp = router.clone().oneshot(route(uri, key)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri} {key}");
        }
        assert_eq!(
            *rec.0.lock().unwrap(),
            want,
            "serve.prefix_cache_per_key = {per_key}"
        );
    }
}

/// With the partition on and no key to partition by, the server refuses to start: it would look
/// on and do nothing. Keys that are all empty count as none, as they do for auth.
#[test]
fn a_partitioned_cache_without_a_key_is_refused_at_startup() {
    let mut cfg = Config::default();
    assert!(check_prefix_cache_partition(&cfg).is_ok(), "off, no key");
    cfg.serve.prefix_cache_per_key = true;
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
    cfg.serve.prefix_cache_per_key = true;
    let state = AppState::headless("m", Arc::new(cfg));
    let e = serve_state(state, "127.0.0.1:0".parse().unwrap())
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("serve.api_keys"), "{e}");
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
        _tool_choice: Option<&str>,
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
        })
    }
}

/// B83: `usage.prompt_tokens` is the whole prompt and the cached part is reported under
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

/// The SSE frames of a streamed response, `data:` payloads in order.
async fn sse_frames(resp: Response) -> Vec<String> {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec())
        .unwrap()
        .lines()
        .filter_map(|l| l.strip_prefix("data: ").map(str::to_owned))
        .collect()
}

/// B137: `stream_options.include_usage` ends the stream with one chunk carrying `usage` and an
/// empty `choices` array, after the finish chunk and before `[DONE]`. Without the option, no
/// chunk carries `usage`.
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        Err(ContextLengthExceeded {
            message: "too long".into(),
        }
        .into())
    }
}

/// B86: an over-long prompt is the client's to fix — `400 context_length_exceeded`, which
/// OpenAI clients act on, not the `500` they retry unchanged.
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
    assert_eq!(v["error"]["message"], "too long");
}

/// B86 on a stream: the `200` is already out, so the over-long prompt arrives as the terminal
/// error frame — carrying the same typed error as the non-streaming `400`, not a generic
/// `server_error` a client cannot tell from a crash — and `[DONE]` still closes the stream.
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
    assert_eq!(err["error"]["message"], "too long");
}

/// B86: a body over the size limit is `413` and a body without a JSON content type `415` — not
/// the `400` a malformed body gets — still in the OpenAI error envelope.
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

/// B137: the bearer check runs on the headers, before the body is read. A client without a
/// token whose body never finishes arriving still gets its 401 at once.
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

/// B137: `-1` is the "unset" sentinel llama.cpp-style clients send for `seed` and `max_tokens`;
/// it is accepted as unset, and any other negative value is still refused.
#[tokio::test]
async fn minus_one_seed_and_max_tokens_mean_unset() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"seed":-1,"max_tokens":-1,"max_completion_tokens":-1}"#,
    ))
    .unwrap();
    assert_eq!((p.seed, p.max_tokens), (None, None));
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"seed":18446744073709551615,"max_tokens":7}"#,
    ))
    .unwrap();
    assert_eq!((p.seed, p.max_tokens), (Some(u64::MAX), Some(7)));
    for bad in [
        r#""seed":-2"#,
        r#""max_tokens":-5"#,
        r#""max_tokens":4294967296"#,
    ] {
        let raw = format!(r#"{{"model":"m","messages":[],{bad}}}"#);
        assert!(serde_json::from_str::<ChatRequest>(&raw).is_err(), "{bad}");
    }

    let resp = post_chat(
        router_for(Arc::new(EchoGen("a"))),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"seed":-1,"max_tokens":-1}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
}

/// Sits in a "prefill" that emits nothing, polling `cancel` the way a real prefill loop does,
/// and records whether the latch reached it. Bounded, so a broken hang-up path fails the test
/// instead of hanging it.
struct HangGen {
    entered: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}
impl ChatGenerator for HangGen {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.entered.store(true, Ordering::Relaxed);
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(5) {
            if cancel.load(Ordering::Relaxed) {
                self.cancelled.store(true, Ordering::Relaxed);
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 0,
            cached_tokens: 0,
        })
    }
}

/// Wait (bounded) for `flag` to be set.
async fn eventually(flag: &AtomicBool, within: Duration) -> bool {
    let started = Instant::now();
    while !flag.load(Ordering::Relaxed) {
        if started.elapsed() > within {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    true
}

/// Serve a [`HangGen`] on a real socket, send one chat request, hang up once the generation
/// is running, and report whether the hang-up reached the generator's `cancel` latch.
async fn hang_up_reaches_the_generator(stream: bool) -> bool {
    use tokio::io::AsyncWriteExt;
    let entered = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let g: Arc<dyn ChatGenerator> = Arc::new(HangGen {
        entered: entered.clone(),
        cancelled: cancelled.clone(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = router_for(g);
    let server = tokio::spawn(async move { axum::serve(listener, router).await });
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    let body = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
    );
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    sock.write_all(head.as_bytes()).await.unwrap();
    sock.write_all(body.as_bytes()).await.unwrap();
    assert!(
        eventually(&entered, Duration::from_secs(2)).await,
        "the generation never started"
    );
    drop(sock);
    let reached = eventually(&cancelled, Duration::from_secs(2)).await;
    server.abort();
    reached
}

/// B85: a non-streaming client that hangs up mid-generation cancels it, so its slot is not
/// held to `max_tokens` for nobody.
#[tokio::test]
async fn a_non_streaming_hang_up_cancels_the_generation() {
    assert!(hang_up_reaches_the_generator(false).await);
}

/// B85: a streaming client that hangs up while nothing is being sent — a long prefill — cancels
/// the generation at once, not at the next delta.
#[tokio::test]
async fn a_streaming_hang_up_during_prefill_cancels_the_generation() {
    assert!(hang_up_reaches_the_generator(true).await);
}

// --- response_format, prompt counting, keep-alive, body limit ------------------------------

fn format_of(raw: &str) -> Result<Option<ResponseFormat>, ParamError> {
    GenParams::from_request(&req(&format!(
        r#"{{"model":"m","messages":[],"response_format":{raw}}}"#
    )))
    .map(|p| p.response_format)
}

/// B137: `response_format` is validated into a value the generator acts on — `text` is no
/// constraint, the two JSON kinds carry their schema — and a type or shape this server does
/// not do is a `400` naming the field, never a quietly unconstrained reply.
#[test]
fn response_format_parses_and_refuses_what_it_cannot_do() {
    let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}});
    assert_eq!(format_of("null"), Ok(None));
    assert_eq!(format_of(r#"{"type":"text"}"#), Ok(None));
    assert_eq!(
        format_of(r#"{"type":"json_object"}"#),
        Ok(Some(ResponseFormat::JsonObject))
    );
    assert_eq!(
        format_of(&format!(
            r#"{{"type":"json_schema",
                     "json_schema":{{"name":"x","strict":true,"schema":{schema}}}}}"#
        )),
        Ok(Some(ResponseFormat::JsonSchema(schema.clone())))
    );
    // llama.cpp's spelling: a schema beside `json_object`.
    assert_eq!(
        format_of(&format!(r#"{{"type":"json_object","schema":{schema}}}"#)),
        Ok(Some(ResponseFormat::JsonSchema(schema)))
    );
    assert_eq!(
        ResponseFormat::JsonObject.schema(),
        serde_json::json!({"type": "object"})
    );
    // `json_schema` with no schema, or a `null` one, is any JSON value.
    for any in [
        r#"{"type":"json_schema"}"#,
        r#"{"type":"json_schema","json_schema":{"name":"x"}}"#,
        r#"{"type":"json_schema","json_schema":{"name":"x","schema":null}}"#,
        r#"{"type":"json_schema","json_schema":null}"#,
    ] {
        assert_eq!(
            format_of(any),
            Ok(Some(ResponseFormat::JsonSchema(serde_json::json!({})))),
            "{any}"
        );
    }
    for bad in [
        r#"{"type":"xml"}"#,
        r#"{"type":"json_schema","json_schema":"x"}"#,
        r#"{"type":"json_schema","json_schema":{"schema":"object"}}"#,
        r#"{"type":"json_object","schema":[]}"#,
        r#""json_object""#,
        r#"{"kind":"json_object"}"#,
    ] {
        let e = format_of(bad).expect_err(bad);
        assert_eq!(e.param, "response_format", "{bad}");
    }
    assert!(format_of(r#"{"type":"xml"}"#)
        .unwrap_err()
        .message
        .contains("\"xml\""));
}

/// Records the `response_format` each `chat` call was handed.
#[derive(Default)]
struct FormatProbe(std::sync::Mutex<Vec<Option<ResponseFormat>>>);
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
        _tool_choice: Option<&str>,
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
        })
    }
}

/// Through the router: the validated format reaches the generator, and a bad one is a `400`
/// before it does — on a stream as well, which must not open.
#[tokio::test]
async fn response_format_reaches_the_generator_or_is_a_400() {
    let probe = Arc::new(FormatProbe::default());
    let router = router_for(probe.clone());
    let ok = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
                     "response_format":{"type":"json_object"}}"#;
    assert_eq!(post_chat(router.clone(), ok).await.status(), StatusCode::OK);
    for stream in [false, true] {
        let bad = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream},
                     "response_format":{{"type":"yaml"}}}}"#
        );
        let resp = post_chat(router.clone(), &bad).await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["param"], "response_format");
    }
    assert_eq!(
        *probe.0.lock().unwrap(),
        vec![Some(ResponseFormat::JsonObject)]
    );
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
        _tool_choice: Option<&str>,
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
        _tool_choice: Option<&str>,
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

/// A generator that prepares every request — its prompt `tokens` long against a context of
/// `limit` — and counts what the server calls: `prepares`, `prepared` (`chat_prepared` handed
/// back its own state) and `chats` (plain `chat`).
#[derive(Default)]
struct CountGen {
    tokens: u32,
    limit: Option<u32>,
    prepares: AtomicU64,
    prepared: AtomicU64,
    chats: AtomicU64,
}

/// The state [`CountGen`] prepares, which `chat_prepared` must get back.
struct CountState(u32);
impl ChatGenerator for CountGen {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.prepares.fetch_add(1, Ordering::Relaxed);
        Ok(Some(PreparedRequest::new(
            self.tokens,
            self.limit,
            CountState(self.tokens),
        )))
    }

    fn chat_prepared(
        &self,
        prepared: PreparedRequest,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        let CountState(tokens) = prepared.into_state().expect("our own prepared state");
        self.prepared.fetch_add(1, Ordering::Relaxed);
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: tokens,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        self.chats.fetch_add(1, Ordering::Relaxed);
        on_delta(Delta::Content("ok".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: self.tokens,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }
}

/// B10a/B82: an over-long prompt is refused from its count — `400 context_length_exceeded`
/// in OpenAI's wording, on a stream too (no `200` and error frame), and before it takes a
/// slot: here the only slot is held throughout, and the refusal still arrives at once. A
/// prompt that fits, or a generator that knows no limit, generates as before.
#[tokio::test]
async fn an_over_long_prompt_is_refused_before_it_takes_a_slot() {
    let long = Arc::new(CountGen {
        tokens: 100,
        limit: Some(99),
        ..Default::default()
    });
    let state = AppState::new(long.clone(), "m", 1, Arc::new(Config::default()));
    let held = state.models[0].slots.clone().acquire_owned().await.unwrap();
    let router = build_router(state);
    for stream in [false, true] {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        );
        let resp = tokio::time::timeout(Duration::from_secs(2), post_chat(router.clone(), &body))
            .await
            .expect("an over-long prompt waited for a slot");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "stream={stream}");
        let v = body_json(resp).await;
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["param"], "messages");
        assert_eq!(
            v["error"]["message"],
            "This model's maximum context length is 99 tokens. However, your messages \
             resulted in 100 tokens. Please reduce the length of the messages."
        );
    }
    drop(held);
    assert_eq!(long.prepared.load(Ordering::Relaxed), 0);
    assert_eq!(long.chats.load(Ordering::Relaxed), 0);

    for (tokens, limit) in [(99, Some(99)), (100_000, None)] {
        let g = Arc::new(CountGen {
            tokens,
            limit,
            ..Default::default()
        });
        let resp = post_chat(
            router_for(g.clone()),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK, "{tokens} / {limit:?}");
        assert_eq!(body_json(resp).await["usage"]["prompt_tokens"], tokens);
    }
}

/// Sleeps before its one delta: a long prefill, as the client sees it.
struct SlowFirstToken(Duration);
impl ChatGenerator for SlowFirstToken {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> anyhow::Result<ChatOutcome> {
        std::thread::sleep(self.0);
        on_delta(Delta::Content("late".into()));
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }
}

/// The raw SSE body of a streamed reply with `sse_keepalive_secs = secs`, over a first token
/// that takes longer than one interval.
async fn slow_stream_body(secs: u64) -> String {
    let mut cfg = Config::default();
    cfg.serve.sse_keepalive_secs = secs;
    let g: Arc<dyn ChatGenerator> = Arc::new(SlowFirstToken(Duration::from_millis(1600)));
    let resp = post_chat(
        build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
    )
    .await;
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// B137: a stream that goes quiet past the keep-alive interval carries an SSE comment line,
/// which parsers ignore and idle-timeout proxies count as traffic; `0` sends none. The reply
/// itself is the same either way.
#[tokio::test]
async fn a_quiet_stream_carries_keep_alive_comments_unless_disabled() {
    let comment = |body: &str| body.lines().any(|l| l.starts_with(':'));
    let on = slow_stream_body(1).await;
    assert!(comment(&on), "no keep-alive comment: {on:?}");
    let off = slow_stream_body(0).await;
    assert!(!comment(&off), "keep-alive sent while disabled: {off:?}");
    for body in [&on, &off] {
        assert!(body.contains("\"late\""), "{body:?}");
        assert!(body.contains("[DONE]"), "{body:?}");
    }
    assert_eq!(
        sse_keep_alive(&Config::default()),
        Some(Duration::from_secs(15))
    );
}

/// A keep-alive interval too large for axum's timer (`Instant::now() + interval` overflows)
/// is held to [`MAX_SSE_KEEPALIVE`] rather than panicking the stream.
#[tokio::test]
async fn a_huge_keep_alive_interval_is_bounded_not_a_panic() {
    let mut cfg = Config::default();
    cfg.serve.sse_keepalive_secs = u64::MAX;
    assert_eq!(sse_keep_alive(&cfg), Some(MAX_SSE_KEEPALIVE));
    let g: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
    let frames = sse_frames(
        post_chat(
            build_router(AppState::new(g, "m", 1, Arc::new(cfg))),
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
}

/// A request is prepared ONCE — the server hands the prepared state back
/// through `chat_prepared` and never calls `chat`, streamed or not. A generator that
/// prepares nothing keeps being served by `chat`.
#[tokio::test]
async fn a_request_is_prepared_once_and_generated_from_its_preparation() {
    for stream in [false, true] {
        let g = Arc::new(CountGen {
            tokens: 7,
            ..Default::default()
        });
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"stream":{stream}}}"#
        );
        let resp = post_chat(router_for(g.clone()), &body).await;
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();
        let counts = |c: &AtomicU64| c.load(Ordering::Relaxed);
        assert_eq!(
            (counts(&g.prepares), counts(&g.prepared), counts(&g.chats)),
            (1, 1, 0),
            "stream={stream}"
        );
    }
    let probe = Arc::new(FormatProbe::default());
    let resp = post_chat(
        router_for(probe.clone()),
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        probe.0.lock().unwrap().len(),
        1,
        "a non-preparing generator still chats"
    );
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

/// B82: `serve.max_body_bytes` is the body limit — a body over it is a `413`, one under it is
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

/// Counts the preparations running at once and the most there ever were; each takes a while,
/// so simultaneous requests overlap if nothing bounds them.
#[derive(Default)]
struct SlowPrepare {
    running: AtomicU64,
    most: AtomicU64,
    prepares: AtomicU64,
}
impl SlowPrepare {
    fn slow_prepare(&self) {
        self.prepares.fetch_add(1, Ordering::Relaxed);
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(150));
        self.running.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ChatGenerator for SlowPrepare {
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
        _tool_choice: Option<&str>,
        _params: &GenParams,
    ) -> anyhow::Result<Option<PreparedRequest>> {
        self.slow_prepare();
        Ok(None)
    }

    fn prepare_completion(&self, prompt: &str) -> anyhow::Result<Option<(u32, Option<u32>)>> {
        self.slow_prepare();
        Ok(Some((prompt.len() as u32, None)))
    }

    fn complete(
        &self,
        _prompt: &str,
        _params: &GenParams,
        _cancel: &Arc<AtomicBool>,
        on_text: &mut dyn FnMut(&str),
    ) -> anyhow::Result<ChatOutcome> {
        on_text("ok");
        Ok(ChatOutcome {
            finish: Finish::Stop,
            prompt_tokens: 1,
            completion_tokens: 1,
            cached_tokens: 0,
        })
    }

    fn chat(
        &self,
        _messages: &[ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&str>,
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
        })
    }
}

/// Preparation is admitted per model, as many at once as the model has slots: a burst of
/// requests never runs more preparations than that, though it does run that many.
#[tokio::test]
async fn concurrent_preparations_are_bounded_by_the_slots() {
    let g = Arc::new(SlowPrepare::default());
    let router = build_router(AppState::new(
        g.clone(),
        "m",
        2,
        Arc::new(Config::default()),
    ));
    let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let all = (0..5).map(|_| post_chat(router.clone(), body));
    for resp in futures_util::future::join_all(all).await {
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(g.prepares.load(Ordering::Relaxed), 5);
    assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
}

/// A raw completion's prompt count runs under the same per-model bound as a chat request's
/// preparation, sharing its permits: a mixed burst never prepares more at once than the model
/// has slots.
#[tokio::test]
async fn completion_preparations_share_the_chat_bound() {
    let g = Arc::new(SlowPrepare::default());
    let router = build_router(AppState::new(
        g.clone(),
        "m",
        2,
        Arc::new(Config::default()),
    ));
    let chat = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let raw = r#"{"model":"m","prompt":"hi"}"#;
    let all = (0..6).map(|i| {
        let router = router.clone();
        async move {
            let (uri, body) = if i % 2 == 0 {
                ("/v1/chat/completions", chat)
            } else {
                ("/v1/completions", raw)
            };
            router
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap()
        }
    });
    for resp in futures_util::future::join_all(all).await {
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(g.prepares.load(Ordering::Relaxed), 6);
    assert_eq!(g.most.load(Ordering::SeqCst), 2, "the bound, and no less");
}

/// A request waiting to be prepared that the client abandons gives its place back: it is never
/// prepared, and the permits are all there afterwards.
#[tokio::test]
async fn an_abandoned_wait_for_preparation_is_cancelled() {
    let g = Arc::new(SlowPrepare::default());
    let state = AppState::new(g.clone(), "m", 1, Arc::new(Config::default()));
    let prepares = state.models[0].prepares.clone();
    let held = prepares.clone().acquire_owned().await.unwrap();
    let waited = tokio::time::timeout(
        Duration::from_millis(200),
        post_chat(
            build_router(state),
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        ),
    )
    .await;
    assert!(waited.is_err(), "the request must still be waiting");
    drop(held);
    assert_eq!(prepares.available_permits(), 1);
    assert_eq!(g.prepares.load(Ordering::Relaxed), 0);
}
