//! Sanitized client request regression fixtures for `/v1/messages`, `/v1/responses`, and
//! `/v1/chat/completions` covering Claude Code, the Anthropic SDK, Codex, and the OpenAI SDK.

use super::*;
use crate::tests::{capture_log, logged};
use infr_chat::{Effort, Thinking};
use serde_json::{Value, json};

const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

const CLAUDE_CODE_FIXTURE: &str = include_str!("fixtures/claude_code_messages.json");
const ANTHROPIC_SDK_FIXTURE: &str = include_str!("fixtures/anthropic_sdk_messages.json");
const CODEX_FIXTURE: &str = include_str!("fixtures/codex_responses.json");
const OPENAI_SDK_FIXTURE: &str = include_str!("fixtures/openai_sdk_chat.json");

fn load_fixture(raw: &str) -> Value {
    serde_json::from_str(raw).expect("valid fixture JSON")
}

fn post_with_headers(path: &str, body: &Value, headers: &[(&str, &str)]) -> Request<Body> {
    let mut request = post(path, body.to_string());
    let map = request.headers_mut();
    for &(name, value) in headers {
        map.insert(
            axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            value.parse().unwrap(),
        );
    }
    request
}

async fn send_fixture(
    script: Script,
    path: &str,
    body: &Value,
    headers: &[(&str, &str)],
) -> (Reply, Vec<Seen>) {
    let seen = script.seen.clone();
    let reply = Reply::read(serving(script), post_with_headers(path, body, headers)).await;
    let recorded = std::mem::take(&mut *seen.lock().unwrap());
    (reply, recorded)
}

fn json_body(reply: &Reply) -> Value {
    let (_, body) = reply.0.split_once("\n\n").unwrap();
    serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {}", reply.0))
}

fn sse_body(reply: &Reply) -> &str {
    let (head, body) = reply.0.split_once("\n\n").unwrap();
    assert_eq!(
        head,
        "200\ncache-control: no-cache\ncontent-type: text/event-stream"
    );
    body
}

fn chat_sse_frames(reply: &Reply) -> Vec<Value> {
    let body = sse_body(reply);
    let frames: Vec<&str> = body
        .split_terminator("\n\n")
        .map(|line| line.strip_prefix("data: ").expect("data: frame"))
        .collect();
    assert_eq!(frames.last(), Some(&"[DONE]"), "{body}");
    frames[..frames.len() - 1]
        .iter()
        .map(|raw| serde_json::from_str(raw).unwrap_or_else(|e| panic!("{e}: {raw}")))
        .collect()
}

#[tokio::test]
async fn claude_code_messages_fixture_streams_events_and_preserves_history() {
    let req = load_fixture(CLAUDE_CODE_FIXTURE);
    let headers = [
        ("anthropic-version", "2023-06-01"),
        (
            "anthropic-beta",
            "claude-code-20250219,interleaved-thinking-2025-05-14",
        ),
    ];
    let script = Script {
        steps: &[
            Think("Now edit the port."),
            Say("Updating port."),
            Call(
                "Edit",
                r#"{"file_path":"/workspace/src/main.rs","old_string":"3000","new_string":"8080"}"#,
            ),
        ],
        prompt: Some(42),
        reasoning_tokens: 4,
        ..Script::default()
    };

    let (reply, recorded) = send_fixture(script, MESSAGES, &req, &headers).await;
    assert_eq!(reply.status(), 200, "{}", reply.0);

    let seen = recorded
        .iter()
        .find(|s| s.call == "chat")
        .expect("chat call");
    assert_eq!(seen.params.max_tokens, Some(4096));
    assert!(seen.params.messages_api);
    assert_eq!(
        seen.params.thinking,
        Some(ThinkingAsk {
            thinking: Thinking::On { effort: None },
            field: "thinking",
        })
    );
    let tools: Value = serde_json::from_str(&seen.tools).unwrap();
    let tool_names: Vec<&str> = tools
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(tool_names, ["Read", "Edit", "Bash"]);
    assert!(
        seen.messages
            .contains("Inspect files before editing and keep changes minimal.")
    );
    assert!(seen.messages.contains("toolu_01ReadMainRs"));
    assert!(seen.messages.contains("let port = 3000;"));

    let events = messages_stream::events(sse_body(&reply));
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(
        names,
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    assert_eq!(
        events[0].1["message"]["usage"],
        json!({
            "input_tokens": 42,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 0,
        })
    );
    let message_delta = &events[events.len() - 2].1;
    assert_eq!(message_delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(
        message_delta["usage"],
        json!({
            "input_tokens": 5,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 2,
            "output_tokens": 5,
            "output_tokens_details": {"thinking_tokens": 4},
        })
    );

    let joined = messages_stream::without_ids(messages_stream::joined(&events));
    assert_eq!(joined["model"], "m");
    assert_eq!(joined["stop_reason"], "tool_use");
    assert_eq!(joined["content"][0]["type"], "thinking");
    assert_eq!(joined["content"][1]["text"], "Updating port.");
    assert_eq!(joined["content"][2]["name"], "Edit");
    assert_eq!(joined["content"][2]["input"]["new_string"], "8080");
}

#[tokio::test]
async fn anthropic_sdk_messages_fixture_maps_stop_reasons_streamed_and_whole() {
    let base = load_fixture(ANTHROPIC_SDK_FIXTURE);
    let headers = [("anthropic-version", "2023-06-01")];

    let cases: &[(&[Step], Finish, &str)] = &[
        (
            &[Call("get_weather", r#"{"city":"Zagreb"}"#)],
            Finish::Stop,
            "tool_use",
        ),
        (&[Say("It is 21C in Zagreb.")], Finish::Stop, "end_turn"),
        (&[Say("Partial")], Finish::Length, "max_tokens"),
    ];

    for &(steps, finish, expected_stop_reason) in cases {
        let make_script = || Script {
            steps,
            end: Ok(finish),
            ..Script::default()
        };

        let mut whole_req = base.clone();
        whole_req["stream"] = json!(false);
        let (whole_reply, _) = send_fixture(make_script(), MESSAGES, &whole_req, &headers).await;
        assert_eq!(whole_reply.status(), 200, "{}", whole_reply.0);
        let whole_json = json_body(&whole_reply);
        assert_eq!(whole_json["stop_reason"], expected_stop_reason);

        let mut stream_req = base.clone();
        stream_req["stream"] = json!(true);
        let (stream_reply, _) = send_fixture(make_script(), MESSAGES, &stream_req, &headers).await;
        let events = messages_stream::events(sse_body(&stream_reply));
        let joined = messages_stream::joined(&events);
        assert_eq!(
            messages_stream::without_ids(joined),
            messages_stream::without_ids(whole_json),
            "{expected_stop_reason}"
        );
    }
}

#[tokio::test]
async fn codex_responses_fixture_streams_and_handles_hosted_tool_and_previous_id() {
    let req = load_fixture(CODEX_FIXTURE);
    capture_log();
    let log_start = logged().len();

    let script = Script {
        steps: &[
            Think("Now summarize."),
            Say("Found infr-core and infr-server."),
            Call("shell", r#"{"command":["cargo","--version"]}"#),
        ],
        prompt: Some(30),
        reasoning_tokens: 3,
        ..Script::default()
    };

    let (reply, recorded) = send_fixture(script, RESPONSES, &req, &[]).await;
    assert_eq!(reply.status(), 200, "{}", reply.0);

    let warned = logged()[log_start..]
        .iter()
        .any(|line| line.contains("level=WARN ") && line.contains("web_search"));
    assert!(warned, "expected a warning log for dropped web_search tool");

    let seen = recorded
        .iter()
        .find(|s| s.call == "chat")
        .expect("chat call");
    assert_eq!(
        seen.params.thinking,
        Some(ThinkingAsk {
            thinking: Thinking::On {
                effort: Some(Effort::Medium),
            },
            field: "reasoning.effort",
        })
    );
    let tools: Value = serde_json::from_str(&seen.tools).unwrap();
    let tools = tools.as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], "shell");
    assert!(
        seen.messages
            .contains("You are Codex, a coding agent running in a terminal.")
    );
    assert!(seen.messages.contains("Stay inside /workspace."));
    assert!(seen.messages.contains("call_codex_ls_1"));

    let events = responses_stream::events(sse_body(&reply));
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names.first(), Some(&"response.created"));
    assert_eq!(names.get(1), Some(&"response.in_progress"));
    assert_eq!(names.last(), Some(&"response.completed"));
    assert!(names.contains(&"response.reasoning_text.delta"));
    assert!(names.contains(&"response.output_text.delta"));
    assert!(names.contains(&"response.function_call_arguments.delta"));

    let joined = responses_stream::without_ids(responses_stream::joined(&events));
    assert_eq!(joined["status"], "completed");
    assert_eq!(joined["model"], "m");
    assert_eq!(joined["store"], false);
    assert_eq!(joined["parallel_tool_calls"], true);
    assert_eq!(joined["output"][0]["type"], "reasoning");
    assert_eq!(joined["output"][1]["type"], "message");
    assert_eq!(joined["output"][2]["type"], "function_call");
    assert_eq!(joined["output"][2]["name"], "shell");
    assert_eq!(
        joined["usage"],
        json!({
            "input_tokens": 7,
            "input_tokens_details": {"cached_tokens": 2},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 3},
            "total_tokens": 12,
        })
    );

    let mut stateful_req = req;
    stateful_req["previous_response_id"] = json!("resp_sanitized_prev");
    let (refused, _) = send_fixture(Script::default(), RESPONSES, &stateful_req, &[]).await;
    assert_eq!(refused.status(), 400, "{}", refused.0);
    let refused_json = json_body(&refused);
    assert_eq!(refused_json["error"]["type"], "invalid_request_error");
    assert_eq!(refused_json["error"]["param"], "previous_response_id");
}

#[tokio::test]
async fn openai_sdk_chat_fixture_completes_tool_round_trip_streamed_and_whole() {
    let stream_turn1 = load_fixture(OPENAI_SDK_FIXTURE);
    let mut whole_turn1 = stream_turn1.clone();
    whole_turn1["stream"] = json!(false);
    whole_turn1
        .as_object_mut()
        .unwrap()
        .remove("stream_options");

    let turn1_steps: &[Step] = &[Call("get_time", r#"{"timezone":"Asia/Tokyo"}"#)];

    let (whole_reply, _) =
        send_fixture(Script::playing(turn1_steps), CHAT, &whole_turn1, &[]).await;
    assert_eq!(whole_reply.status(), 200, "{}", whole_reply.0);
    let whole_json = json_body(&whole_reply);
    assert_eq!(whole_json["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        whole_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_time"
    );
    assert_eq!(whole_json["usage"]["total_tokens"], 12);
    let call_id = whole_json["choices"][0]["message"]["tool_calls"][0]["id"]
        .as_str()
        .unwrap()
        .to_owned();

    let (stream_reply, _) =
        send_fixture(Script::playing(turn1_steps), CHAT, &stream_turn1, &[]).await;
    let chunks = chat_sse_frames(&stream_reply);
    assert_eq!(chunks.len(), 4, "{chunks:?}");
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(
        chunks[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "get_time"
    );
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(chunks[3]["choices"], json!([]));
    assert_eq!(
        chunks[3]["usage"],
        json!({
            "prompt_tokens": 7,
            "completion_tokens": 5,
            "total_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": 2},
        })
    );

    // Round-trip turn 2: send the assistant tool call and its tool result back.
    let mut stream_turn2 = stream_turn1;
    stream_turn2["tool_choice"] = json!("auto");
    let messages = stream_turn2["messages"].as_array_mut().unwrap();
    messages.push(json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": "get_time",
                "arguments": "{\"timezone\":\"Asia/Tokyo\"}",
            },
        }],
    }));
    messages.push(json!({
        "role": "tool",
        "tool_call_id": call_id,
        "content": "09:00 JST",
    }));

    let mut whole_turn2 = stream_turn2.clone();
    whole_turn2["stream"] = json!(false);
    whole_turn2
        .as_object_mut()
        .unwrap()
        .remove("stream_options");

    let turn2_steps: &[Step] = &[Say("It is 09:00 JST in Tokyo.")];
    let (whole2, recorded2) =
        send_fixture(Script::playing(turn2_steps), CHAT, &whole_turn2, &[]).await;
    assert_eq!(whole2.status(), 200, "{}", whole2.0);
    let whole2_json = json_body(&whole2);
    assert_eq!(whole2_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        whole2_json["choices"][0]["message"]["content"],
        "It is 09:00 JST in Tokyo."
    );
    let seen2 = recorded2
        .iter()
        .find(|s| s.call == "chat")
        .expect("chat call");
    assert!(seen2.messages.contains(&call_id));
    assert!(seen2.messages.contains("09:00 JST"));

    let (stream2, _) = send_fixture(Script::playing(turn2_steps), CHAT, &stream_turn2, &[]).await;
    let chunks2 = chat_sse_frames(&stream2);
    assert_eq!(chunks2.len(), 4, "{chunks2:?}");
    assert_eq!(
        chunks2[1]["choices"][0]["delta"]["content"],
        "It is 09:00 JST in Tokyo."
    );
    assert_eq!(chunks2[2]["choices"][0]["finish_reason"], "stop");
    assert_eq!(chunks2[3]["choices"], json!([]));
    assert_eq!(chunks2[3]["usage"]["total_tokens"], 12);
}
