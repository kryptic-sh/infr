//! `/v1/responses`, `/v1/responses/input_tokens`, and `/v1/chat/completions/input_tokens`:
//! request parsing, response shape, Codex reasoning replay, hosted tool handling, stateless
//! refusals, and token counting.

use super::*;
use crate::tests::{capture_log, logged};
use infr_chat::{Effort, Thinking};
use serde_json::{Value, json};

const RESPONSES: &str = "/v1/responses";
const RESPONSES_COUNT: &str = "/v1/responses/input_tokens";
const CHAT_COUNT: &str = "/v1/chat/completions/input_tokens";

fn body(extra: &str) -> String {
    format!(r#"{{"model":"m","input":"hi"{extra}}}"#)
}

fn parts(reply: &Reply) -> (u16, Value) {
    let (_, body) = reply.0.split_once("\n\n").unwrap();
    let body = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {}", reply.0));
    (reply.status(), body)
}

async fn send(script: Script, path: &str, body: String) -> (u16, Value) {
    parts(&Reply::read(serving(script), post(path, body)).await)
}

async fn handed(path: &str, body: String) -> Seen {
    let script = Script {
        prompt: Some(11),
        ..Script::default()
    };
    let seen = script.seen.clone();
    let reply = Reply::read(serving(script), post(path, body)).await;
    assert_eq!(reply.status(), 200, "{}", reply.0);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    seen.into_iter().next().expect("a call")
}

fn openai_error(message: &str, param: Option<&str>, code: Option<&str>) -> Value {
    json!({
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    })
}

#[tokio::test]
async fn a_plain_reply_has_the_responses_shape() {
    let (status, mut reply) = send(Script::default(), RESPONSES, body("")).await;
    assert_eq!(status, 200, "{reply}");
    let id = reply["id"].take();
    let id_str = id.as_str().unwrap();
    assert!(id_str.starts_with("resp_"), "{id}");
    let tail = id_str.strip_prefix("resp_").unwrap();
    let created_at = reply["created_at"].take();
    assert!(created_at.as_i64().unwrap() > 0, "{created_at}");
    assert_eq!(
        reply,
        json!({
            "id": null,
            "object": "response",
            "created_at": null,
            "status": "completed",
            "error": null,
            "incomplete_details": null,
            "model": "m",
            "output": [{
                "id": format!("msg_{tail}_0"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": "Hello world",
                    "annotations": [],
                }],
            }],
            "parallel_tool_calls": true,
            "store": false,
            "usage": {
                "input_tokens": 7,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens": 5,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 12,
            },
        })
    );
}

#[tokio::test]
async fn instructions_and_string_input_reach_the_generator() {
    let req = json!({
        "model": "m",
        "instructions": "Be concise.",
        "input": "Hello there",
    });
    let seen = handed(RESPONSES, req.to_string()).await;
    let chat = json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello there"},
        ]
    });
    let chat_seen = handed(CHAT, chat.to_string()).await;
    assert_eq!(seen.messages, chat_seen.messages);
}

#[tokio::test]
async fn structured_input_items_and_tool_loop_match_chat_completions() {
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let responses = json!({
        "model": "m",
        "instructions": "Follow tools.",
        "tools": [{
            "type": "function",
            "name": "weather",
            "description": "The weather",
            "parameters": schema,
        }],
        "tool_choice": {"type": "function", "name": "weather"},
        "parallel_tool_calls": false,
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "Use C."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "call_id": "call_1", "name": "weather", "arguments": "{\"city\":\"Pula\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "Sunny, 20C"},
            {"role": "user", "content": [{"type": "text", "text": "Thanks"}]},
        ],
    });
    let chat = json!({
        "model": "m",
        "tools": [{
            "type": "function",
            "function": {"name": "weather", "description": "The weather", "parameters": schema},
        }],
        "tool_choice": {"type": "function", "function": {"name": "weather"}},
        "parallel_tool_calls": false,
        "messages": [
            {"role": "system", "content": "Follow tools."},
            {"role": "developer", "content": "Use C."},
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Pula\"}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20C"},
            {"role": "user", "content": "Thanks"},
        ],
    });
    let ours = handed(RESPONSES, responses.to_string()).await;
    let theirs = handed(CHAT, chat.to_string()).await;
    assert_eq!(ours.messages, theirs.messages);
    assert_eq!(ours.tools, theirs.tools);
    assert_eq!(ours.tool_choice, theirs.tool_choice);
    assert_eq!(ours.params.single_tool_call, theirs.params.single_tool_call);
}

#[tokio::test]
async fn reasoning_and_tool_calls_round_trip_through_encrypted_content() {
    let script = Script {
        steps: &[
            Think("Check Paris weather."),
            Say("Calling tool."),
            Call("weather", r#"{"city":"Paris"}"#),
        ],
        reasoning_tokens: 4,
        ..Script::default()
    };
    let req = json!({
        "model": "m",
        "input": "Weather in Paris?",
        "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}],
        "reasoning": {"effort": "high", "summary": "auto"},
    });
    let (status, first) = send(script, RESPONSES, req.to_string()).await;
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["status"], "completed");
    assert_eq!(
        first["usage"]["output_tokens_details"],
        json!({"reasoning_tokens": 4})
    );
    let resp_id = first["id"].as_str().unwrap();
    let output = first["output"].as_array().unwrap();
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["type"], "reasoning");
    let encrypted = output[0]["encrypted_content"].as_str().unwrap();
    assert!(!encrypted.is_empty());
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[2]["type"], "function_call");
    let call_id = output[2]["call_id"].as_str().unwrap();
    assert_eq!(call_id, tool_call_id(resp_id, 0));

    // Replay the reasoning, function_call, and function_call_output on turn 2.
    let mut next_input = output.clone();
    next_input.push(json!({
        "type": "function_call_output",
        "call_id": call_id,
        "output": [{"type": "input_text", "text": "18C"}],
    }));
    let turn2 = json!({
        "model": "m",
        "input": next_input,
        "tools": [{"type": "function", "name": "weather", "parameters": {"type": "object"}}],
    });
    let seen = handed(RESPONSES, turn2.to_string()).await;
    let chat = json!({
        "model": "m",
        "messages": [
            {
                "role": "assistant",
                "content": "Calling tool.",
                "reasoning_content": "Check Paris weather.",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"},
                }],
            },
            {"role": "tool", "tool_call_id": call_id, "content": "18C"},
        ]
    });
    let chat_seen = handed(CHAT, chat.to_string()).await;
    assert_eq!(seen.messages, chat_seen.messages);
}

#[tokio::test]
async fn foreign_encrypted_content_is_ignored_without_error() {
    let req = json!({
        "model": "m",
        "input": [
            {"type": "reasoning", "encrypted_content": "gAAAAABopaque_from_openai"},
            {"role": "user", "content": "hi"},
        ]
    });
    let seen = handed(RESPONSES, req.to_string()).await;
    assert!(!seen.messages.contains("assistant"), "{}", seen.messages);
}

#[tokio::test]
async fn parallel_tool_calls_false_is_forwarded_and_echoed() {
    let req = json!({
        "model": "m",
        "input": "hi",
        "parallel_tool_calls": false,
    });
    let seen = handed(RESPONSES, req.to_string()).await;
    assert!(seen.params.single_tool_call);

    let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["parallel_tool_calls"], false);
}

#[tokio::test]
async fn store_true_is_accepted_and_answered_false() {
    let req = json!({"model": "m", "input": "hi", "store": true});
    let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["store"], false);
}

#[tokio::test]
async fn previous_response_id_and_conversation_are_refused_by_name() {
    for (field, value) in [
        ("previous_response_id", json!("resp_123")),
        ("conversation", json!("conv_123")),
        ("conversation", json!({"id": "conv_123"})),
    ] {
        for path in [RESPONSES, RESPONSES_COUNT] {
            let mut req = json!({"model": "m", "input": "hi"});
            req[field] = value.clone();
            let (status, reply) = send(Script::default(), path, req.to_string()).await;
            assert_eq!(status, 400, "{path} {field}: {reply}");
            assert_eq!(
                reply,
                openai_error(
                    &format!("unsupported parameter: {field} is not supported by this server"),
                    Some(field),
                    None,
                )
            );
        }
    }

    // Null values are treated as absent.
    let req = json!({
        "model": "m",
        "input": "hi",
        "previous_response_id": null,
        "conversation": null,
    });
    let (status, _) = send(Script::default(), RESPONSES, req.to_string()).await;
    assert_eq!(status, 200);
}

#[tokio::test]
async fn hosted_tools_are_dropped_with_a_warning_unless_forced() {
    capture_log();
    let req = json!({
        "model": "m",
        "input": "search and weather",
        "tools": [
            {"type": "web_search"},
            {"type": "function", "name": "weather", "parameters": {"type": "object"}},
        ],
    });
    let seen = handed(RESPONSES, req.to_string()).await;
    assert_eq!(
        seen.tools,
        r#"[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}]"#
    );
    let warned = logged()
        .into_iter()
        .any(|l| l.contains("level=WARN ") && l.contains("web_search"));
    assert!(warned, "expected a warning log for dropped web_search tool");

    // Forcing a hosted tool via tool_choice is refused.
    let forced = json!({
        "model": "m",
        "input": "search",
        "tools": [{"type": "web_search"}],
        "tool_choice": {"type": "web_search"},
    });
    let (status, reply) = send(Script::default(), RESPONSES, forced.to_string()).await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["param"], "tool_choice");
    assert!(
        reply["error"]["message"]
            .as_str()
            .unwrap()
            .contains("web_search"),
        "{reply}"
    );
}

#[tokio::test]
async fn truncated_replies_are_marked_incomplete_with_reason() {
    for end in [Finish::Length, Finish::ContextFull] {
        let script = Script {
            steps: &[Say("Partial")],
            end: Ok(end),
            ..Script::default()
        };
        let req = json!({"model": "m", "input": "hi", "max_output_tokens": 5});
        let (status, reply) = send(script, RESPONSES, req.to_string()).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["status"], "incomplete");
        assert_eq!(
            reply["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(reply["output"][0]["status"], "incomplete");
    }
}

#[tokio::test]
async fn reasoning_effort_and_text_format_reach_the_generator() {
    let req = json!({
        "model": "m",
        "input": "hi",
        "reasoning": {"effort": "xhigh"},
        "text": {
            "verbosity": "low",
            "format": {
                "type": "json_schema",
                "name": "answer",
                "strict": true,
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            }
        }
    });
    let seen = handed(RESPONSES, req.to_string()).await;
    assert_eq!(
        seen.params.thinking,
        Some(ThinkingAsk {
            thinking: Thinking::On {
                effort: Some(Effort::Xhigh)
            },
            field: "reasoning.effort",
        })
    );
    assert_eq!(
        seen.params.response_format,
        Some(ResponseFormat::JsonSchema(
            json!({"type": "object", "properties": {"ok": {"type": "boolean"}}})
        ))
    );

    let json_obj = json!({
        "model": "m",
        "input": "hi",
        "text": {"format": {"type": "json_object"}},
    });
    let seen = handed(RESPONSES, json_obj.to_string()).await;
    assert_eq!(
        seen.params.response_format,
        Some(ResponseFormat::JsonObject)
    );
}

#[tokio::test]
async fn image_inputs_and_stateless_item_references_are_refused() {
    for input in [
        json!([{"role": "user", "content": [{"type": "input_image", "image_url": "http://x"}]}]),
        json!([{"role": "user", "content": [{"type": "image_url", "image_url": "http://x"}]}]),
        json!([{"type": "function_call_output", "call_id": "c1", "output": [{"type": "input_image"}]}]),
        json!([{"type": "item_reference", "id": "item_1"}]),
    ] {
        let req = json!({"model": "m", "input": input});
        let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
        assert_eq!(status, 400, "{reply}");
        assert_eq!(reply["error"]["param"], "input");
        assert_eq!(reply["error"]["type"], "invalid_request_error");
    }
}

#[tokio::test]
async fn unknown_model_falls_back_to_default_model() {
    for path in [RESPONSES, RESPONSES_COUNT] {
        let req = json!({"model": "gpt-5-unknown", "input": "hi"});
        let script = Script {
            prompt: Some(9),
            ..Script::default()
        };
        let (status, reply) = send(script, path, req.to_string()).await;
        assert_eq!(status, 200, "{path}: {reply}");
        if path == RESPONSES {
            assert_eq!(reply["model"], "m");
        }
    }
}

#[tokio::test]
async fn input_tokens_routes_count_prompts_without_generating() {
    let responses_req = json!({
        "model": "m",
        "instructions": "Be brief.",
        "input": "Hello",
    });
    let chat_req = json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
    });
    for (path, req) in [
        (RESPONSES_COUNT, responses_req.to_string()),
        (CHAT_COUNT, chat_req.to_string()),
    ] {
        for tokens in [11, 5000] {
            let script = Script {
                prompt: Some(tokens),
                ..Script::default()
            };
            let seen = script.seen.clone();
            let (status, reply) = send(script, path, req.clone()).await;
            assert_eq!(status, 200, "{path}: {reply}");
            assert_eq!(
                reply,
                json!({
                    "object": "response.input_tokens",
                    "input_tokens": tokens,
                })
            );
            let calls: Vec<_> = seen.lock().unwrap().iter().map(|s| s.call).collect();
            assert_eq!(calls, ["prepare"]);
        }

        // Backend that cannot prepare answers 500 with OpenAI error shape.
        let (status, reply) = send(Script::default(), path, req.clone()).await;
        assert_eq!(status, 500, "{path}: {reply}");
        assert_eq!(reply["error"]["type"], "server_error");
    }
}

#[tokio::test]
async fn input_tokens_routes_count_metrics_as_answered_or_failed() {
    let answered = Counted {
        ok: 1.0,
        prompt_tokens: 0.0,
        cached_tokens: 0.0,
        generated_tokens: 0.0,
        ..Counted::OK
    };
    for (path, req) in [(RESPONSES_COUNT, body("")), (CHAT_COUNT, chat_body(""))] {
        for (prompt, want) in [(Some(11), answered), (None, Counted::FAILED)] {
            let script = Script {
                prompt,
                ..Script::default()
            };
            let state = AppState::new(Arc::new(script), "m", 1, Arc::new(Config::default()));
            let router = build_router(state.clone());
            Reply::read(router.clone(), post(path, req.clone())).await;
            assert_eq!(Counted::read(router).await, want, "{path} {prompt:?}");
            let window = state.stats.drain(Duration::from_secs(1));
            assert_eq!((window.completed, window.cancelled), (1, 0), "{path}");
        }
    }
}

#[tokio::test]
async fn generator_refusal_of_response_format_names_text_format() {
    let script = Script {
        refuses: Some("schema too complex"),
        ..Script::default()
    };
    let (status, reply) = send(script, RESPONSES, body("")).await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["param"], "text.format");
    assert_eq!(reply["error"]["message"], "schema too complex");
}

#[tokio::test]
async fn custom_tools_and_custom_tool_choice_reach_the_generator_and_emit_custom_tool_call() {
    use infr_chat::{CustomTool, CustomToolFormat, GrammarSyntax};

    let lark = "start: \"*** Begin Patch\\n\" /[^*]+/ \"*** End Patch\"";
    let req = json!({
        "model": "m",
        "input": "Add a file",
        "tools": [
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Patch files",
                "format": {"type": "grammar", "syntax": "lark", "definition": lark},
            },
            {
                "type": "custom",
                "name": "notes",
                "format": {"type": "text"},
            },
            {
                "type": "function",
                "name": "weather",
                "parameters": {"type": "object"},
            }
        ],
        "tool_choice": {"type": "custom", "name": "apply_patch"},
    });

    const PATCH_TEXT: &str = "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch";
    let script = Script {
        steps: &[CustomCall("apply_patch", PATCH_TEXT)],
        prompt: Some(15),
        ..Script::default()
    };
    let seen = script.seen.clone();
    let (status, mut reply) = send(script, RESPONSES, req.to_string()).await;
    assert_eq!(status, 200, "{reply}");
    let id = reply["id"].take().as_str().unwrap().to_owned();
    let tail = id.strip_prefix("resp_").unwrap();
    assert_eq!(reply["status"], "completed");
    assert_eq!(
        reply["output"],
        json!([{
            "type": "custom_tool_call",
            "id": format!("ctc_{tail}_0"),
            "status": "completed",
            "call_id": tool_call_id(&id, 0),
            "name": "apply_patch",
            "input": PATCH_TEXT,
        }])
    );

    let recorded = std::mem::take(&mut *seen.lock().unwrap());
    let chat_seen = recorded.iter().find(|s| s.call == "chat").expect("chat");
    assert_eq!(
        chat_seen.tool_choice,
        Some(ToolChoice::Custom("apply_patch".into()))
    );
    assert_eq!(
        chat_seen.params.custom_tools,
        vec![
            CustomTool {
                name: "apply_patch".into(),
                format: CustomToolFormat::Grammar {
                    syntax: GrammarSyntax::Lark,
                    definition: lark.into(),
                },
            },
            CustomTool {
                name: "notes".into(),
                format: CustomToolFormat::Text,
            },
        ]
    );
    // Custom tools project to template-compatible function schemas with `input: string`.
    let tools_val: Value = serde_json::from_str(&chat_seen.tools).unwrap();
    assert_eq!(tools_val[0]["type"], "function");
    assert_eq!(tools_val[0]["function"]["name"], "apply_patch");
    assert_eq!(
        tools_val[0]["function"]["parameters"]["properties"]["input"]["type"],
        "string"
    );

    // Free/auto dialect calls (`Delta::ToolCall` wrapping `{"input": ...}`) also map to
    // `custom_tool_call` when the tool name is declared as `custom`.
    let free_script = Script {
        steps: &[Call("notes", r#"{"input":"hello \"world\""}"#)],
        ..Script::default()
    };
    let free_req = json!({
        "model": "m",
        "input": "Write a note",
        "tools": [{"type": "custom", "name": "notes"}],
        "tool_choice": "auto",
    });
    let (status, free_reply) = send(free_script, RESPONSES, free_req.to_string()).await;
    assert_eq!(status, 200, "{free_reply}");
    assert_eq!(free_reply["output"][0]["type"], "custom_tool_call");
    assert_eq!(free_reply["output"][0]["name"], "notes");
    assert_eq!(free_reply["output"][0]["input"], r#"hello "world""#);
}

#[tokio::test]
async fn custom_tool_call_and_custom_tool_call_output_round_trip_through_history() {
    let raw_patch = "*** Begin Patch\n+line with \"quotes\" and {braces}\n*** End Patch";
    let responses = json!({
        "model": "m",
        "tools": [{"type": "custom", "name": "apply_patch"}],
        "input": [
            {"role": "user", "content": "Patch it"},
            {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_patch_1",
                "name": "apply_patch",
                "input": raw_patch,
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch_1",
                "output": [{"type": "input_text", "text": "Applied."}],
            },
        ],
    });
    let chat = json!({
        "model": "m",
        "tools": [{
            "type": "function",
            "function": {
                "name": "apply_patch",
                "parameters": {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                    "additionalProperties": false,
                },
            },
        }],
        "messages": [
            {"role": "user", "content": "Patch it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_patch_1",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": json!({"input": raw_patch}).to_string(),
                    },
                }],
            },
            {"role": "tool", "tool_call_id": "call_patch_1", "content": "Applied."},
        ],
    });
    let ours = handed(RESPONSES, responses.to_string()).await;
    let theirs = handed(CHAT, chat.to_string()).await;
    assert_eq!(ours.messages, theirs.messages);
    assert_eq!(ours.tools, theirs.tools);
}

#[tokio::test]
async fn malformed_custom_tool_definitions_choices_and_inputs_are_refused() {
    for bad_tools in [
        json!([{"type": "custom", "name": ""}]),
        json!([{"type": "custom", "name": "p", "description": 123}]),
        json!([{"type": "custom", "name": "p", "format": "text"}]),
        json!([{"type": "custom", "name": "p", "format": {"type": "yaml"}}]),
        json!([{"type": "custom", "name": "p", "format": {"type": "grammar", "syntax": "ebnf", "definition": "a"}}]),
        json!([{"type": "custom", "name": "p", "format": {"type": "grammar", "syntax": "lark"}}]),
        json!([{"type": "custom", "name": "p", "format": {"type": "grammar", "syntax": "regex", "definition": ""}}]),
        json!([{"type": "custom", "name": "dup"}, {"type": "function", "name": "dup"}]),
        json!([{"type": "function", "name": "dup"}, {"type": "custom", "name": "dup"}]),
    ] {
        let req = json!({"model": "m", "input": "hi", "tools": bad_tools});
        let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
        assert_eq!(status, 400, "{req}: {reply}");
        assert_eq!(reply["error"]["param"], "tools", "{reply}");
    }

    let tools = json!([
        {"type": "custom", "name": "apply_patch"},
        {"type": "function", "name": "weather", "parameters": {"type": "object"}},
    ]);
    for bad_choice in [
        json!({"type": "custom"}),
        json!({"type": "custom", "name": ""}),
        json!({"type": "custom", "name": "missing"}),
        json!({"type": "custom", "name": "weather"}),
        json!({"type": "function", "name": "apply_patch"}),
    ] {
        let req = json!({
            "model": "m",
            "input": "hi",
            "tools": tools,
            "tool_choice": bad_choice,
        });
        let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
        assert_eq!(status, 400, "{bad_choice}: {reply}");
        assert_eq!(reply["error"]["param"], "tool_choice", "{reply}");
    }

    for bad_input in [
        json!([{"type": "custom_tool_call", "name": "apply_patch", "input": "x"}]),
        json!([{"type": "custom_tool_call", "call_id": "c1", "input": "x"}]),
        json!([{"type": "custom_tool_call", "call_id": "c1", "name": "apply_patch", "input": {"k": 1}}]),
        json!([{"type": "custom_tool_call_output", "output": "ok"}]),
    ] {
        let req = json!({"model": "m", "input": bad_input});
        let (status, reply) = send(Script::default(), RESPONSES, req.to_string()).await;
        assert_eq!(status, 400, "{bad_input}: {reply}");
        assert_eq!(reply["error"]["param"], "input", "{reply}");
    }
}
