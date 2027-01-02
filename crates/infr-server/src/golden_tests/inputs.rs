//! What each generation route hands the generator.

use super::*;
use infr_chat::{Effort, Thinking, ToolCall};

/// Compact, with keys out of alphabetical order, as the generator must receive it.
const TOOLS: &str = r#"[{"type":"function","function":{"name":"weather","description":"Now.","parameters":{"type":"object","properties":{"city":{"type":"string"},"at":{"type":"string"}}}}}]"#;

/// Send `body` to `path` of a server capping replies at `reply_max`, and return what the
/// generator was handed.
async fn handed(path: &str, body: String, reply_max: u32) -> Vec<Seen> {
    let script = Script::default();
    let seen = script.seen.clone();
    let mut cfg = Config::default();
    cfg.serve.max_reply_tokens = reply_max;
    let router = build_router(AppState::new(Arc::new(script), "m", 1, Arc::new(cfg)));
    let reply = Reply::read(router, post(path, body)).await;
    assert_eq!(reply.status(), 200, "{}", reply.0);
    std::mem::take(&mut *seen.lock().unwrap())
}

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
        ..ChatMessage::default()
    }
}

#[tokio::test]
async fn a_replayed_tool_loop_reaches_the_generator_in_order() {
    let messages = concat!(
        r#"[{"role":"system","content":"Be brief."},"#,
        r#"{"role":"user","content":[{"type":"text","text":"Weather in "},{"type":"text","text":"Paris?"}]},"#,
        r#"{"role":"assistant","content":null,"reasoning_content":"Look it up.","tool_calls":"#,
        r#"[{"id":"abc123XYZ","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\",\"at\":\"noon\"}"}}]},"#,
        r#"{"role":"tool","tool_call_id":"abc123XYZ","name":"weather","content":"Rain."},"#,
        r#"{"role":"user","content":"And tomorrow?"}]"#,
    );
    let expected = vec![
        message("system", "Be brief."),
        message("user", "Weather in Paris?"),
        ChatMessage {
            reasoning_content: Some("Look it up.".into()),
            tool_calls: Some(vec![ToolCall {
                name: "weather".into(),
                arguments: serde_json::json!({"city": "Paris", "at": "noon"}),
                id: Some("abc123XYZ".into()),
                arguments_not_json: false,
            }]),
            ..message("assistant", "")
        },
        ChatMessage {
            tool_call_id: Some("abc123XYZ".into()),
            name: Some("weather".into()),
            ..message("tool", "Rain.")
        },
        message("user", "And tomorrow?"),
    ];
    for stream in [false, true] {
        let body = format!(
            r#"{{"model":"m","messages":{messages},"tools":{TOOLS},"tool_choice":{{"type":"function","function":{{"name":"weather"}}}},"max_tokens":1000,"temperature":0.5,"seed":3,"stop":"END"{}}}"#,
            stream_field(stream)
        );
        let call = |call| Seen {
            call,
            messages: format!("{expected:?}"),
            tools: TOOLS.to_owned(),
            tool_choice: Some(ToolChoice::Function("weather".into())),
            prompt: String::new(),
            params: GenParams {
                max_tokens: Some(100),
                temperature: Some(0.5),
                seed: Some(3),
                stop: vec!["END".into()],
                stream,
                ..GenParams::default()
            },
        };
        assert_eq!(
            handed(CHAT, body, 100).await,
            [call("prepare"), call("chat")]
        );
    }
}

#[tokio::test]
async fn a_raw_prompt_reaches_the_generator_as_sent() {
    for stream in [false, true] {
        let body = format!(
            r#"{{"model":"m","prompt":" Once\nupon ","max_tokens":1000,"temperature":0.5{}}}"#,
            stream_field(stream)
        );
        let prompt = " Once\nupon ".to_owned();
        assert_eq!(
            handed(TEXT, body, 100).await,
            [
                Seen {
                    call: "prepare_completion",
                    prompt: prompt.clone(),
                    ..Seen::default()
                },
                Seen {
                    call: "complete",
                    prompt,
                    params: GenParams {
                        max_tokens: Some(100),
                        temperature: Some(0.5),
                        stream,
                        ..GenParams::default()
                    },
                    ..Seen::default()
                },
            ]
        );
    }
}

/// Every field has a value of its own, so one that is dropped or crossed with another shows.
/// The parameters are spelled out whole, so a new one has to be given a value here.
#[tokio::test]
async fn every_sampling_field_reaches_the_generator() {
    let sampling = concat!(
        r#","max_tokens":50,"temperature":0.5,"top_p":0.75,"top_k":4,"seed":3,"#,
        r#""presence_penalty":0.25,"frequency_penalty":-0.25,"repeat_penalty":1.25,"#,
        r#""repeat_last_n":32,"min_p":0.125,"logit_bias":{"5":2,"9":-3},"#,
        r#""stop":["END","STOP"],"top_logprobs":6"#,
    );
    let params = |response_format, single_tool_call, thinking| GenParams {
        single_tool_call,
        thinking,
        max_tokens: Some(50),
        temperature: Some(0.5),
        top_p: Some(0.75),
        top_k: Some(4),
        seed: Some(3),
        presence_penalty: Some(0.25),
        frequency_penalty: Some(-0.25),
        repeat_penalty: Some(1.25),
        repeat_last_n: Some(32),
        min_p: Some(0.125),
        logit_bias: vec![(5, 2.0), (9, -3.0)],
        logprobs: true,
        top_logprobs: 6,
        stop: vec!["END".into(), "STOP".into()],
        stop_outside_reasoning: false,
        response_format,
        messages_api: false,
        thinking_beside_effort: false,
        unlisted_tools: Vec::new(),
        custom_tools: Vec::new(),
        tenant: None,
        session: None,
        stream: false,
    };

    let extra = format!(
        r#"{sampling},"logprobs":true,"parallel_tool_calls":false,"reasoning_effort":"xhigh","response_format":{{"type":"json_schema","json_schema":{{"schema":{{"type":"object"}}}}}}"#
    );
    let format = ResponseFormat::JsonSchema(serde_json::json!({"type": "object"}));
    let seen = handed(CHAT, chat_body(&extra), 100).await;
    assert_eq!(seen.len(), 2);
    for call in seen {
        assert_eq!(
            call.params,
            params(
                Some(format.clone()),
                true,
                Some(asked(Some(Effort::Xhigh), "reasoning_effort"))
            ),
            "{}",
            call.call
        );
    }

    let extra = format!(r#"{sampling},"logprobs":true"#);
    let seen = handed(TEXT, completion_body(&extra), 100).await;
    assert_eq!(seen.last().unwrap().params, params(None, false, None));
}

/// `max_completion_tokens` wins over `max_tokens`, and only then is the cap applied.
#[tokio::test]
async fn the_reply_budget_handed_over_is_capped() {
    for (path, extra, want) in [
        (CHAT, "", None),
        (CHAT, r#","max_tokens":7"#, Some(7)),
        (CHAT, r#","max_tokens":1000"#, Some(100)),
        (
            CHAT,
            r#","max_completion_tokens":1000,"max_tokens":7"#,
            Some(100),
        ),
        (
            CHAT,
            r#","max_completion_tokens":8,"max_tokens":1000"#,
            Some(8),
        ),
        (TEXT, "", None),
        (TEXT, r#","max_tokens":7"#, Some(7)),
        (TEXT, r#","max_tokens":1000"#, Some(100)),
    ] {
        let seen = handed(path, body_for(path, extra), 100).await;
        assert_eq!(
            seen.last().unwrap().params.max_tokens,
            want,
            "{path} {extra}"
        );
    }
}

#[tokio::test]
async fn each_tool_choice_reaches_the_generator() {
    for (choice, want) in [
        (r#""auto""#, ToolChoice::Auto),
        (r#""none""#, ToolChoice::None),
        (r#""required""#, ToolChoice::Required),
        (
            r#"{"type":"function","function":{"name":"weather"}}"#,
            ToolChoice::Function("weather".into()),
        ),
    ] {
        let extra = format!(r#","tools":{TOOLS},"tool_choice":{choice}"#);
        let seen = handed(CHAT, chat_body(&extra), 100).await;
        assert_eq!(seen.len(), 2);
        for call in seen {
            assert_eq!(call.tool_choice, Some(want.clone()), "{choice}");
            assert_eq!(call.tools, TOOLS, "{choice}");
        }
    }
}

fn asked(effort: Option<Effort>, field: &'static str) -> ThinkingAsk {
    ThinkingAsk {
        thinking: Thinking::On { effort },
        field,
    }
}

/// `null` asks for nothing, `none` is off, and `enable_thinking` is heard where no effort says
/// more.
#[tokio::test]
async fn the_reasoning_fields_reach_the_generator() {
    let off = |field| ThinkingAsk {
        thinking: Thinking::Off,
        field,
    };
    let effort = "reasoning_effort";
    let switch = "chat_template_kwargs.enable_thinking";
    let low = Some(asked(Some(Effort::Low), effort));
    for (extra, want) in [
        ("", None),
        (r#","reasoning_effort":null"#, None),
        (r#","chat_template_kwargs":{"enable_thinking":null}"#, None),
        (r#","reasoning_effort":"none""#, Some(off(effort))),
        (r#","reasoning_effort":"low""#, low),
        (
            r#","reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":true}"#,
            low,
        ),
        (
            r#","chat_template_kwargs":{"enable_thinking":true}"#,
            Some(asked(None, switch)),
        ),
        (
            r#","chat_template_kwargs":{"enable_thinking":false}"#,
            Some(off(switch)),
        ),
    ] {
        for call in handed(CHAT, chat_body(extra), 100).await {
            assert_eq!(call.params.thinking, want, "{extra}");
        }
    }
}

/// Only `false` limits a reply to one call, and the calls of the history stay.
#[tokio::test]
async fn parallel_tool_calls_false_reaches_the_generator() {
    let history = concat!(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"},"#,
        r#"{"role":"assistant","content":null,"tool_calls":["#,
        r#"{"id":"a","type":"function","function":{"name":"weather","arguments":"{}"}},"#,
        r#"{"id":"b","type":"function","function":{"name":"weather","arguments":"{}"}}]},"#,
        r#"{"role":"tool","tool_call_id":"a","content":"1"},"#,
        r#"{"role":"tool","tool_call_id":"b","content":"2"}]"#,
    );
    for (field, single) in [
        ("", false),
        (r#","parallel_tool_calls":null"#, false),
        (r#","parallel_tool_calls":true"#, false),
        (r#","parallel_tool_calls":false"#, true),
    ] {
        for call in handed(CHAT, format!("{history}{field}}}"), 100).await {
            assert_eq!(call.params.single_tool_call, single, "{field}");
        }
    }
}

#[tokio::test]
async fn hints_and_neutral_values_change_nothing() {
    let plain = handed(CHAT, chat_body(""), 100).await;
    for field in [
        r#""functions":null"#,
        r#""functions":[]"#,
        r#""function_call":null"#,
        r#""function_call":"none""#,
        r#""modalities":["text"]"#,
        r#""modalities":null"#,
        r#""audio":null"#,
        r#""web_search_options":null"#,
        r#""moderation":null"#,
        r#""store":true,"metadata":{"a":"b"},"user":"u","service_tier":"auto""#,
        r#""verbosity":"low""#,
    ] {
        let seen = handed(CHAT, chat_body(&format!(",{field}")), 100).await;
        assert_eq!(seen, plain, "{field}");
    }
    let marked = concat!(
        r#"{"model":"m","messages":[{"role":"user","cache_control":{"type":"ephemeral"},"#,
        r#""function_call":null,"content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}"#,
    );
    assert_eq!(handed(CHAT, marked.to_owned(), 100).await, plain);
}

#[tokio::test]
async fn every_role_the_server_takes_reaches_the_generator() {
    for role in ["system", "developer", "user", "assistant", "tool"] {
        let body = format!(r#"{{"model":"m","messages":[{{"role":"{role}","content":"hi"}}]}}"#);
        let seen = handed(CHAT, body, 100).await;
        let want = format!("{:?}", [message(role, "hi")]);
        assert_eq!(seen.last().unwrap().messages, want);
    }
}

/// Session-affinity hints (`prompt_cache_key` on OpenAI routes, `metadata.user_id` on
/// `/v1/messages`, and the `x-session-id` header fallback) reach `GenParams.session` as a
/// deterministic hash, with body fields winning over headers and empty strings ignored.
#[tokio::test]
async fn session_hints_reach_the_generator_as_hashed_ids() {
    async fn sent(path: &str, body: String, hdr: Option<&str>) -> Option<u64> {
        let script = Script::default();
        let seen = script.seen.clone();
        let router = build_router(AppState::new(
            Arc::new(script),
            "m",
            1,
            Arc::new(Config::default()),
        ));
        let mut req = post(path, body);
        if let Some(id) = hdr {
            req.headers_mut()
                .insert("x-session-id", id.parse().unwrap());
        }
        let reply = Reply::read(router, req).await;
        assert_eq!(reply.status(), 200, "{}", reply.0);
        seen.lock().unwrap().last().unwrap().params.session
    }

    let expected = crate::request::session_key_hash("sess-alpha");
    assert!(expected.is_some());

    // Chat completions: prompt_cache_key wins over x-session-id; empty falls back to header.
    assert_eq!(
        sent(
            CHAT,
            chat_body(r#","prompt_cache_key":"sess-alpha""#),
            Some("other")
        )
        .await,
        expected
    );
    assert_eq!(
        sent(
            CHAT,
            chat_body(r#","prompt_cache_key":"""#),
            Some("sess-alpha")
        )
        .await,
        expected
    );

    // Responses: prompt_cache_key and x-session-id.
    assert_eq!(
        sent(
            "/v1/responses",
            r#"{"model":"m","input":"hi","prompt_cache_key":"sess-alpha"}"#.into(),
            None
        )
        .await,
        expected
    );
    assert_eq!(
        sent(
            "/v1/responses",
            r#"{"model":"m","input":"hi"}"#.into(),
            Some("sess-alpha")
        )
        .await,
        expected
    );

    // Messages: metadata.user_id and x-session-id.
    assert_eq!(
        sent(
            "/v1/messages",
            r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"metadata":{"user_id":"sess-alpha"}}"#.into(),
            None
        )
        .await,
        expected
    );
    assert_eq!(
        sent(
            "/v1/messages",
            r#"{"model":"m","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#.into(),
            Some("sess-alpha")
        )
        .await,
        expected
    );
}
