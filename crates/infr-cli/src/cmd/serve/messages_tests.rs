//! `/v1/messages` over the serve backends' own preparation, which the server's tests stub.

use std::sync::Arc;

use super::tests::{ScriptBackend, cached_qwen3_0_6b, http_post, serve_on_cpu};
use super::thinking_tests::Scripted;
use super::*;
use crate::tests::resolve_cfg;

/// Takes `low` and `medium` alone.
const SOME_LEVELS: &str = "{% if reasoning_effort is defined and reasoning_effort not in \
    ['low', 'medium'] %}{{ raise_exception('no') }}{% endif %}\
    {% if enable_thinking is defined and enable_thinking is false %}quiet{% endif %}\
    {{ messages[0].content }}";

/// The answer of a server over `be` to `body` on `path`: the status and the JSON body.
async fn post(be: ScriptBackend, path: &str, body: &str) -> (u16, serde_json::Value) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let port = listener.local_addr().expect("a local addr").port();
    let server = tokio::spawn(infr_server::serve_listener(
        Arc::new(Scripted(be)),
        "m".into(),
        listener,
        1,
        Arc::new(Config::default()),
    ));
    let (status, raw) = http_post(port, path, body).await;
    server.abort();
    (status, serde_json::from_str(&raw).expect("a JSON body"))
}

#[tokio::test(flavor = "multi_thread")]
async fn a_refused_effort_is_named_as_output_config_effort() {
    let be = ScriptBackend::with_template(SOME_LEVELS, true, &["<think>b</think>c"]);
    let body = r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],
        "output_config":{"effort":"high"}}"#;
    let (status, reply) = post(be, "/v1/messages", body).await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["type"], "invalid_request_error", "{reply}");
    let message = reply["error"]["message"].as_str().expect("a message");
    // `none`, which the template could be told, is no effort of this API's.
    assert_eq!(
        message,
        "output_config.effort \"high\" is not a level this model takes; it takes low, medium"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_sequence_leaves_the_reasoning_of_a_message_alone() {
    let pieces = &["a\n\nb", "</think>", "\n\n", "Hi", "\n\n", "there"];
    let be = ScriptBackend::with_template("{{ messages[0].content }}<think>\n", true, pieces);
    let body = r#"{"model":"m","max_tokens":9,"messages":[{"role":"user","content":"hi"}],
        "stop_sequences":["\n\n"]}"#;
    let (status, reply) = post(be, "/v1/messages", body).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["stop_reason"], "stop_sequence", "{reply}");
    assert_eq!(
        reply["content"],
        serde_json::json!([
            {"type": "thinking", "thinking": "a\n\nb", "signature": ""},
            {"type": "text", "text": "\n\nHi"},
        ])
    );
}

/// `content` with its tool calls' ids left out, which differ from one reply to the next.
fn without_call_ids(mut content: serde_json::Value) -> serde_json::Value {
    for block in content.as_array_mut().expect("blocks") {
        block.as_object_mut().expect("a block").remove("id");
    }
    content
}

/// The `message_start` of a streamed reply, the content its events join into, without the calls'
/// ids, and its `message_delta`. `out` is the reply's body as it left the server, chunk sizes and
/// all: each event is in one chunk, so its `data` line is whole.
fn joined(out: &str) -> (serde_json::Value, serde_json::Value, serde_json::Value) {
    let events = out
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str::<serde_json::Value>(data).expect("JSON data"));
    let (mut content, mut input, mut start, mut end) = (Vec::new(), String::new(), None, None);
    for event in events {
        match event["type"].as_str().expect("a type") {
            "message_start" => start = Some(event),
            "content_block_start" => content.push(event["content_block"].clone()),
            "content_block_delta" => {
                let block = content.last_mut().expect("an open block");
                let delta = &event["delta"];
                if let Some(piece) = delta["partial_json"].as_str() {
                    input.push_str(piece);
                } else {
                    for field in ["text", "thinking"] {
                        if let Some(piece) = delta[field].as_str() {
                            let so_far = block[field].as_str().expect("a string");
                            block[field] = format!("{so_far}{piece}").into();
                        }
                    }
                }
            }
            "content_block_stop" if !input.is_empty() => {
                let block = content.last_mut().expect("an open block");
                block["input"] = serde_json::from_str(&input).expect("whole JSON");
                input.clear();
            }
            "message_delta" => end = Some(event),
            "error" => panic!("{out}"),
            _ => {}
        }
    }
    (
        start.expect("a message_start"),
        without_call_ids(content.into()),
        end.expect("a message_delta"),
    )
}

/// The whole of both routes on a real model, Qwen3-0.6B on the CPU, greedy: a plain reply, a
/// forced tool call, each streamed too, and a count that is the prompt the reply reports.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs Qwen3-0.6B on the CPU: by hand, and the model must be cached"]
async fn a_messages_request_is_answered_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "1024")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let plain = serde_json::json!({
        "model": "qwen3",
        "system": "Answer in one short sentence.",
        "messages": [{"role": "user", "content": "What is 17 plus 25?"}],
        "thinking": {"type": "disabled"},
    });
    let tool = serde_json::json!({
        "model": "qwen3",
        "messages": [{"role": "user", "content": "What is the weather in Pula?"}],
        "tools": [{"name": "weather", "description": "The weather in a city", "input_schema": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
        "tool_choice": {"type": "tool", "name": "weather"},
    });
    for (request, calls) in [(plain, false), (tool, true)] {
        let (status, out) =
            http_post(port, "/v1/messages/count_tokens", &request.to_string()).await;
        assert_eq!(status, 200, "{out}");
        let count: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let mut request = request;
        request["max_tokens"] = 64.into();
        request["temperature"] = 0.into();
        let (status, out) = http_post(port, "/v1/messages", &request.to_string()).await;
        assert_eq!(status, 200, "{out}");
        let reply: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        assert_eq!(reply["type"], "message", "{out}");
        let usage = &reply["usage"];
        let input = usage["input_tokens"].as_u64().expect("a count")
            + usage["cache_read_input_tokens"].as_u64().expect("a count");
        assert_eq!(count["input_tokens"].as_u64(), Some(input), "{out}");
        request["stream"] = true.into();
        let (status, out) = http_post(port, "/v1/messages", &request.to_string()).await;
        assert_eq!(status, 200, "{out}");
        let (start, content, end) = joined(&out);
        // Greedy, so the second reply is the first, with more of its prompt cached.
        assert_eq!(content, without_call_ids(reply["content"].clone()), "{out}");
        assert_eq!(end["delta"]["stop_reason"], reply["stop_reason"], "{out}");
        let counted = end["usage"]["input_tokens"].as_u64().expect("a count")
            + end["usage"]["cache_read_input_tokens"]
                .as_u64()
                .expect("a count");
        assert_eq!(counted, input, "{out}");
        // The start counts the whole prompt, which the end splits into what was cached or not.
        let whole: u64 = [
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ]
        .map(|key| end["usage"][key].as_u64().expect("a count"))
        .iter()
        .sum();
        assert_eq!(
            start["message"]["usage"]["input_tokens"].as_u64(),
            Some(whole),
            "{out}"
        );
        let block = &reply["content"][0];
        if calls {
            assert_eq!(reply["stop_reason"], "tool_use", "{out}");
            assert_eq!(block["type"], "tool_use", "{out}");
            assert_eq!(block["name"], "weather", "{out}");
            assert!(block["input"]["city"].is_string(), "{out}");
        } else {
            assert_eq!(block["type"], "text", "{out}");
            let text = block["text"].as_str().expect("text");
            assert!(text.contains("42"), "{out}");
        }
    }
    server.abort();
}
