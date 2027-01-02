use super::*;
use crate::tests::{
    EchoGen, FormatProbe, TEST_VOCAB, VocabCountingGen, body_json, cpu_status, post_chat, req,
    router_for, test_router,
};
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use tower::ServiceExt;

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
fn absent_sampling_fields_stay_none() {
    // The whole point of Option-everything: a request that says nothing must not override the
    // process defaults (INFR_TEMP/TOP_K/TOP_P), so they stay in force.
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
            r#"{"model":"m","messages":[],"parallel_tool_calls":"false"}"#,
            "parallel_tool_calls",
        ),
        (
            r#"{"model":"m","messages":[],"parallel_tool_calls":0}"#,
            "parallel_tool_calls",
        ),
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
            _tool_choice: Option<&ToolChoice>,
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
                ..Default::default()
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

// --- tool_choice parsing -----------------------------

#[test]
fn tool_choice_string_passes_through() {
    assert_eq!(
        parse_tool_choice(&serde_json::json!("required")).unwrap(),
        ToolChoice::Required
    );
    assert_eq!(
        parse_tool_choice(&serde_json::json!("auto")).unwrap(),
        ToolChoice::Auto
    );
    assert_eq!(
        parse_tool_choice(&serde_json::json!("none")).unwrap(),
        ToolChoice::None
    );
    let err = parse_tool_choice(&serde_json::json!("bogus")).unwrap_err();
    assert_eq!(err.param, "tool_choice");
}

/// A forced `tool_choice` the server cannot honour is a 400, not free text.
///
/// `OaiRenderer::tool_constraint` returns `None` as soon as `tools` is absent — without reading
/// `tool_choice` at all — and `run_chat` treats that as "generate normally". So every case below
/// would produce ordinary assistant text while the client believed it had forced a call.
#[test]
fn a_forced_tool_choice_needs_tools_that_can_satisfy_it() {
    let tools = serde_json::json!([{"function": {"name": "bash"}}]);

    // Rejected: nothing to call.
    for choice in [ToolChoice::Required, ToolChoice::Function("bash".into())] {
        assert!(
            validate_tool_choice(Some(&choice), None).is_err(),
            "{choice:?} with no tools must 400"
        );
        assert!(
            validate_tool_choice(Some(&choice), Some(&serde_json::json!([]))).is_err(),
            "{choice:?} with an empty tools array must 400"
        );
    }
    // Rejected: names no tool that was offered. This is the case that built `{"anyOf": []}`.
    assert!(
        validate_tool_choice(Some(&ToolChoice::Function("bogus".into())), Some(&tools)).is_err()
    );

    // Accepted: policies that are satisfiable without tools, and a name that is present.
    assert!(validate_tool_choice(Some(&ToolChoice::Auto), None).is_ok());
    assert!(
        validate_tool_choice(Some(&ToolChoice::None), None).is_ok(),
        "`none` asks for no tool call, which needs no tools"
    );
    assert!(validate_tool_choice(None, None).is_ok());
    assert!(validate_tool_choice(Some(&ToolChoice::Required), Some(&tools)).is_ok());
    assert!(validate_tool_choice(Some(&ToolChoice::Function("bash".into())), Some(&tools)).is_ok());
}

#[test]
fn tool_choice_named_function_forces_that_tool() {
    let v = serde_json::json!({"type":"function","function":{"name":"bash"}});
    assert_eq!(
        parse_tool_choice(&v).unwrap(),
        ToolChoice::Function("bash".to_string())
    );
}

#[test]
fn named_tool_choice_matching_policy_stays_forced() {
    let other = serde_json::json!([{"type": "function", "function": {"name": "other"}}]);
    for name in ["auto", "none", "required"] {
        let v = serde_json::json!({"type": "function", "function": {"name": name}});
        let choice = parse_tool_choice(&v).unwrap();
        assert_eq!(choice, ToolChoice::Function(name.to_owned()));

        let err = validate_tool_choice(Some(&choice), None).unwrap_err();
        assert_eq!(err.param, "tool_choice", "{name} without tools must 400");

        let err = validate_tool_choice(Some(&choice), Some(&other)).unwrap_err();
        assert_eq!(err.param, "tool_choice", "{name} not in tools must 400");

        let declared = serde_json::json!([{"type": "function", "function": {"name": name}}]);
        assert!(validate_tool_choice(Some(&choice), Some(&declared)).is_ok());
    }
}

#[test]
fn tool_choice_object_without_name_is_an_error_not_auto() {
    // The bug: a forced-tool object lacking function.name silently downgraded to "auto". It must
    // now be a 400 (ParamError), distinguishable from ABSENT (which the caller maps to None).
    let v = serde_json::json!({"type":"function","function":{}});
    let e = parse_tool_choice(&v).unwrap_err();
    assert_eq!(e.param, "tool_choice");
    let v = serde_json::json!({"type":"function"});
    assert!(parse_tool_choice(&v).is_err());
}

#[test]
fn tool_choice_wrong_shape_is_an_error() {
    assert!(parse_tool_choice(&serde_json::json!(42)).is_err());
    assert!(parse_tool_choice(&serde_json::json!(["auto"])).is_err());
}

#[test]
fn empty_function_name_is_rejected_in_tools_and_tool_choice() {
    let tools = serde_json::json!([{"type": "function", "function": {"name": ""}}]);
    let err = validate_tools(Some(&tools)).unwrap_err();
    assert_eq!(err.param, "tools");

    let choice = serde_json::json!({"type": "function", "function": {"name": ""}});
    let err = parse_tool_choice(&choice).unwrap_err();
    assert_eq!(err.param, "tool_choice");
}

#[tokio::test]
async fn stream_options_without_stream_is_a_400() {
    let err = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"stream_options":{"include_usage":true}}"#,
    ))
    .unwrap_err();
    assert_eq!(err.param, "stream_options");

    let err = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"stream":false,"stream_options":{}}"#,
    ))
    .unwrap_err();
    assert_eq!(err.param, "stream_options");

    assert!(
        GenParams::from_request(&req(r#"{"model":"m","messages":[],"stream_options":null}"#,))
            .is_ok()
    );
    assert!(
        GenParams::from_request(&req(
            r#"{"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":true}}"#,
        ))
        .is_ok()
    );

    let router = router_for(Arc::new(EchoGen("alpha")));
    let resp = post_chat(
        router,
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "stream_options":{"include_usage":true}}"#,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let v = body_json(resp).await;
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "stream_options");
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

/// The vocabulary size is asked for only when a request carries a `logit_bias` to check: a
/// request without one must not pay for it.
#[tokio::test]
async fn the_vocab_size_is_read_only_for_a_logit_bias() {
    let calls = Arc::new(AtomicU64::new(0));
    let generator: Arc<dyn ChatGenerator> = Arc::new(VocabCountingGen(calls.clone()));
    let base = r#""model":"m","messages":[{"role":"user","content":"hi"}]"#;
    for extra in ["", r#","logit_bias":{}"#, r#","logit_bias":null"#] {
        let resp = post_chat(router_for(generator.clone()), &format!("{{{base}{extra}}}")).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0, "asked without a bias");
    let body = format!(r#"{{{base},"logit_bias":{{"3":-100}}}}"#);
    let resp = post_chat(router_for(generator), &body).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(calls.load(Ordering::Relaxed), 1, "the bias was not checked");
}

/// The new request checks answer an OpenAI-shaped 400 naming the parameter, on a streaming
/// request as well — the `logit_bias` vocabulary check included, which needs the routed
/// generator — and the neutral values still get a reply.
#[tokio::test]
async fn unsupported_and_invalid_sampling_fields_are_400s() {
    let generator: Arc<dyn ChatGenerator> = Arc::new(EchoGen("a"));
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
            let resp = post_chat(router_for(generator.clone()), &body).await;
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
    let resp = post_chat(router_for(generator), &body).await;
    assert_eq!(resp.status(), StatusCode::OK, "{body}");
}

/// `-1` is the "unset" sentinel llama.cpp-style clients send for `seed` and `max_tokens`; it is
/// accepted as unset, and any other negative value is still refused.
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

/// A whole-number float is its integer in every integer field, as in `n` and `top_logprobs`:
/// clients that hold numbers as floats send `5.0`. A fraction is still refused.
#[test]
fn a_whole_number_float_reads_as_its_integer() {
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"seed":5.0,"max_tokens":7.0,"top_k":4e1}"#,
    ))
    .unwrap();
    assert_eq!(
        (p.seed, p.max_tokens, p.top_k),
        (Some(5), Some(7), Some(40))
    );
    let p = GenParams::from_request(&req(
        r#"{"model":"m","messages":[],"max_completion_tokens":9.0,"seed":-1.0,"max_tokens":-1.0}"#,
    ))
    .unwrap();
    assert_eq!((p.seed, p.max_tokens), (None, Some(9)));
    for bad in [
        r#""seed":1.5"#,
        r#""seed":-2.0"#,
        r#""seed":1e20"#,
        r#""max_tokens":7.5"#,
        r#""max_tokens":4294967296.0"#,
        r#""max_completion_tokens":0.5"#,
    ] {
        let raw = format!(r#"{{"model":"m","messages":[],{bad}}}"#);
        assert!(serde_json::from_str::<ChatRequest>(&raw).is_err(), "{bad}");
    }
    for bad in [
        r#""top_k":1.5"#,
        r#""top_k":1e19"#,
        r#""top_k":1e40"#,
        r#""top_k":"4""#,
        r#""top_k":"40""#,
        r#""top_k":true"#,
    ] {
        let err = GenParams::from_request(&req(&format!(r#"{{"model":"m","messages":[],{bad}}}"#)))
            .unwrap_err();
        assert_eq!(err.param, "top_k", "{bad}: {err:?}");
    }
    let ok = GenParams::from_request(&req(r#"{"model":"m","messages":[],"top_k":40.0}"#)).unwrap();
    assert_eq!(ok.top_k, Some(40));
}

/// A stop sequence is bounded in bytes, as a string or in the array, on both sides of the limit.
#[test]
fn an_over_long_stop_sequence_is_a_400_naming_stop() {
    let parse = |stop: serde_json::Value| {
        let body = serde_json::json!({"model": "m", "messages": [], "stop": stop});
        GenParams::from_request(&req(&body.to_string()))
    };
    let longest = "x".repeat(STOP_SEQUENCE_MAX_BYTES);
    assert_eq!(
        parse(serde_json::json!(longest)).unwrap().stop,
        std::slice::from_ref(&longest)
    );
    for bad in [
        serde_json::json!(format!("{longest}x")),
        serde_json::json!(["END", format!("{longest}x")]),
        // Under the limit in characters, over it in bytes.
        serde_json::json!("é".repeat(STOP_SEQUENCE_MAX_BYTES / 2 + 1)),
    ] {
        assert_eq!(parse(bad).unwrap_err().param, "stop");
    }
}

/// The refusal of an out-of-range integer quotes the number as parsed, before conversion.
#[test]
fn an_out_of_range_integer_is_quoted_as_parsed() {
    let parsed: serde_json::Number = serde_json::from_str("1e40").unwrap();
    for field in ["seed", "max_tokens", "max_completion_tokens"] {
        let raw = format!(r#"{{"model":"m","messages":[],"{field}":1e40}}"#);
        let e = serde_json::from_str::<ChatRequest>(&raw)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(&format!("{parsed} is out of range")),
            "{field}: {e}"
        );
    }
}

/// A float past `i64` is refused as not an integer, rather than clamped as a large integer is.
#[test]
fn a_count_float_past_i64_is_refused() {
    let v = serde_json::json!(1e19);
    let e = whole_number("n", Some(&v)).unwrap_err();
    assert_eq!(e.message, "n must be an integer, got 1e+19");
}

// --- response_format ----------------------------------------------------

fn format_of(raw: &str) -> Result<Option<ResponseFormat>, ParamError> {
    GenParams::from_request(&req(&format!(
        r#"{{"model":"m","messages":[],"response_format":{raw}}}"#
    )))
    .map(|p| p.response_format)
}

/// `response_format` is validated into a value the generator acts on — `text` is no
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
    assert!(
        format_of(r#"{"type":"xml"}"#)
            .unwrap_err()
            .message
            .contains("\"xml\"")
    );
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

/// What llama-server refuses of a tool (`common_chat_tools_parse_oaicompat`).
#[test]
fn a_tool_llama_server_would_refuse_is_refused() {
    for tool in [
        serde_json::json!({"function": {"name": "f"}}),
        serde_json::json!({"type": "custom", "function": {"name": "f"}}),
        serde_json::json!({"type": "function", "function": {"name": "f", "description": 1}}),
        serde_json::json!({"type": "function", "defer_loading": 1, "function": {"name": "f"}}),
    ] {
        let err = validate_tools(Some(&serde_json::json!([tool]))).unwrap_err();
        assert_eq!(err.param, "tools", "{tool}");
    }
}

/// Goose sends one for a tool without a description.
#[test]
fn a_tool_with_a_null_description_is_taken() {
    let tools = serde_json::json!([
        {"type": "function", "function": {"name": "f", "description": null}},
    ]);
    validate_tools(Some(&tools)).unwrap();
}

#[test]
fn replayed_arguments_are_marked_only_where_they_do_not_decode() {
    for (sent, read, not_json) in [
        (r#"{"a":1}"#, serde_json::json!({"a": 1}), false),
        (r#""hello""#, serde_json::json!("hello"), false),
        ("", serde_json::json!({}), false),
        ("{city", serde_json::json!("{city"), true),
    ] {
        let message = serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "f", "arguments": sent}}],
        }))
        .unwrap();
        let calls = crate::oai::dto_to_engine(&message)
            .unwrap()
            .tool_calls
            .unwrap();
        assert_eq!(calls[0].arguments, read, "{sent:?}");
        assert_eq!(calls[0].arguments_not_json, not_json, "{sent:?}");
    }
}
