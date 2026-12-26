use super::*;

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

/// A replayed assistant `reasoning_content` survives `dto_to_engine`, while an omitted or `null`
/// field stays `None`.
#[test]
fn replayed_reasoning_content_survives_dto_to_engine() {
    let with_reasoning = r#"{"role":"assistant","content":null,"reasoning_content":"check weather",
        "tool_calls":[{"id":"a1B2c3D4e","type":"function",
        "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}"#;
    let msg =
        dto_to_engine(&serde_json::from_str::<ChatMessageDto>(with_reasoning).unwrap()).unwrap();
    assert_eq!(msg.reasoning_content.as_deref(), Some("check weather"));

    for raw in [
        r#"{"role":"assistant","content":"hi"}"#,
        r#"{"role":"assistant","content":"hi","reasoning_content":null}"#,
    ] {
        let msg = dto_to_engine(&serde_json::from_str::<ChatMessageDto>(raw).unwrap()).unwrap();
        assert_eq!(msg.reasoning_content, None, "{raw}");
    }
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
            context_full: false,
        }],
        usage: UsageInfo {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            completion_tokens_details: None,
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
            context_full: false,
        }],
        usage: UsageInfo {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            completion_tokens_details: None,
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
            context_full: false,
        }],
        usage: UsageInfo {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
            prompt_tokens_details: PromptTokensDetails { cached_tokens: 0 },
            completion_tokens_details: None,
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
            context_full: false,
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
            context_full: false,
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
            context_full: false,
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
            context_full: false,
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
            context_full: false,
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
            created: 7,
            context_length: None,
        }],
    };
    let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["id"], "my-model");
    assert_eq!(v["data"][0]["object"], "model");
    assert_eq!(v["data"][0]["owned_by"], "local");
    assert_eq!(v["data"][0]["created"], 7);
    assert!(v["data"][0].get("context_length").is_none());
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

// --- make_id uniqueness ------------------------------

#[test]
fn make_id_is_unique_across_rapid_calls() {
    // Two completions minted in the same millisecond (routine under --parallel N) must NOT
    // collide — the monotonic suffix guarantees it even when the ms component is identical.
    let n = 10_000;
    let ids: std::collections::HashSet<String> = (0..n).map(|_| make_id()).collect();
    assert_eq!(ids.len(), n, "make_id produced a collision");
}

// --- usage totals ------------------------------------

#[test]
fn usage_total_is_prompt_plus_completion() {
    // The real fix: total == prompt + completion, from real counts, not content.len()/4.
    let outcome = ChatOutcome {
        finish: Finish::Stop,
        prompt_tokens: 17,
        completion_tokens: 5,
        cached_tokens: 0,
        ..Default::default()
    };
    let usage = UsageInfo::from_outcome(&outcome);
    assert_eq!(usage.total_tokens, 22);
    assert_eq!(
        usage.total_tokens,
        usage.prompt_tokens + usage.completion_tokens
    );
}
