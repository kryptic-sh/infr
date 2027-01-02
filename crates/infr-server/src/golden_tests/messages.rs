//! `/v1/messages` and `/v1/messages/count_tokens`: what each request hands the generator, how the
//! reply and each failure are worded, and how a count is counted.

use super::*;
use infr_chat::{Effort, Thinking};
use serde_json::{Value, json};

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

/// A request for one user message, with `extra` fields (each led by a comma).
fn body(extra: &str) -> String {
    format!(
        r#"{{"model":"m","max_tokens":16,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#
    )
}

/// A request holding `messages`, with room for a reply.
fn with_messages(messages: Value) -> String {
    json!({"model": "m", "max_tokens": 16, "messages": messages}).to_string()
}

/// The status and JSON body of a reply.
fn parts(reply: &Reply) -> (u16, Value) {
    let (_, body) = reply.0.split_once("\n\n").unwrap();
    let body = serde_json::from_str(body).unwrap_or_else(|e| panic!("{e}: {}", reply.0));
    (reply.status(), body)
}

async fn send(script: Script, path: &str, body: String) -> (u16, Value) {
    parts(&Reply::read(serving(script), post(path, body)).await)
}

/// What the generator was handed to prepare for `body`, which is answered `200`.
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

fn error(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

#[tokio::test]
async fn a_plain_reply_is_one_anthropic_message() {
    let (status, mut reply) = send(Script::default(), MESSAGES, body("")).await;
    assert_eq!(status, 200, "{reply}");
    let id = reply["id"].take();
    assert!(id.as_str().unwrap().starts_with("msg_"), "{id}");
    assert_eq!(
        reply,
        json!({
            "id": null,
            "type": "message",
            "role": "assistant",
            "model": "m",
            "content": [{"type": "text", "text": "Hello world"}],
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 5,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 2,
                "output_tokens": 5,
            },
        })
    );
}

#[tokio::test]
async fn a_reply_holds_its_reasoning_text_and_calls_as_blocks_in_order() {
    let script = Script {
        steps: &[
            Think("h"),
            Think("m"),
            Say("Looking"),
            Say("."),
            Call("weather", r#"{"city":"Pula","days":2}"#),
            // A piece without text makes no block of its own.
            Say(""),
            Call("odd", "[1]"),
            Say("Done"),
        ],
        reasoning_tokens: 3,
        ..Script::default()
    };
    let (status, reply) = send(script, MESSAGES, body("")).await;
    assert_eq!(status, 200, "{reply}");
    let id = reply["id"].as_str().unwrap();
    assert_eq!(
        reply["content"],
        json!([
            {"type": "thinking", "thinking": "hm", "signature": ""},
            {"type": "text", "text": "Looking."},
            {"type": "tool_use", "id": tool_call_id(id, 0), "name": "weather",
             "input": {"city": "Pula", "days": 2}},
            {"type": "tool_use", "id": tool_call_id(id, 1), "name": "odd",
             "input": {"value": [1]}},
            {"type": "text", "text": "Done"},
        ])
    );
    assert_eq!(reply["stop_reason"], "tool_use");
    assert_eq!(
        reply["usage"]["output_tokens_details"],
        json!({"thinking_tokens": 3})
    );
}

#[tokio::test]
async fn each_way_a_reply_ends_is_told_as_its_stop_reason() {
    for (end, reason, sequence) in [
        (Finish::Stop, "end_turn", None),
        (Finish::Length, "max_tokens", None),
        (Finish::ContextFull, "model_context_window_exceeded", None),
        (Finish::StopSequence(0), "stop_sequence", Some("END")),
        (Finish::StopSequence(1), "stop_sequence", Some("###")),
    ] {
        let script = Script {
            end: Ok(end),
            ..Script::default()
        };
        // The empty sequence is dropped, so it takes no place in the list.
        let extra = r####","stop_sequences":["","END","###"]"####;
        let (status, reply) = send(script, MESSAGES, body(extra)).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["stop_reason"], reason, "{end:?}");
        assert_eq!(reply["stop_sequence"], json!(sequence), "{end:?}");
    }
}

#[tokio::test]
async fn a_matched_stop_sequence_is_reported_though_the_deadline_passed() {
    let mut cfg = Config::default();
    cfg.serve.request_timeout_secs = 1;
    let cfg = Arc::new(cfg);
    for (end, reason, sequence) in [
        (Finish::StopSequence(0), "stop_sequence", Some("END")),
        (Finish::Stop, "max_tokens", None),
    ] {
        let script = Script {
            end: Ok(end),
            until_cancelled: true,
            ..Script::default()
        };
        let state = AppState::new(Arc::new(script), "m", 1, cfg.clone());
        let request = post(MESSAGES, body(r#","stop_sequences":["END"]"#));
        let (status, reply) = parts(&Reply::read(build_router(state), request).await);
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply["stop_reason"], reason);
        assert_eq!(reply["stop_sequence"], json!(sequence));
    }
}

/// The history, tools and choice of a Messages request are those of the chat request that says
/// the same, so both render one prompt.
#[tokio::test]
async fn a_tool_loop_reaches_the_generator_as_the_chat_request_saying_the_same() {
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}}});
    let anthropic = json!({
        "model": "m",
        "max_tokens": 16,
        "system": [
            {"type": "text", "text": "Be ", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "brief."},
        ],
        "tools": [
            {"name": "weather", "description": "The weather", "input_schema": schema},
            {"type": "custom", "name": "clock", "input_schema": {"type": "object"}},
        ],
        "tool_choice": {"type": "any"},
        "messages": [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Look", "signature": "x"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "thinking", "thinking": " it up.", "signature": "y"},
                {"type": "text", "text": "Checking."},
                {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Pula"}},
                {"type": "tool_use", "id": "toolu_2", "name": "clock", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1",
                 "content": [{"type": "text", "text": "Sunny, "}, {"type": "text", "text": "20C"}]},
                {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true,
                 "content": "no clock"},
            ]},
        ],
    });
    let chat = json!({
        "model": "m",
        "max_tokens": 16,
        "tools": [
            {"type": "function", "function":
                {"name": "weather", "description": "The weather", "parameters": schema}},
            {"type": "function", "function":
                {"name": "clock", "parameters": {"type": "object"}}},
        ],
        "tool_choice": "required",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "Look it up.",
             "tool_calls": [
                {"id": "toolu_1", "type": "function",
                 "function": {"name": "weather", "arguments": "{\"city\":\"Pula\"}"}},
                {"id": "toolu_2", "type": "function",
                 "function": {"name": "clock", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 20C"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: no clock"},
        ],
    });
    let ours = handed(MESSAGES, anthropic.to_string()).await;
    let theirs = handed(CHAT, chat.to_string()).await;
    assert_eq!(ours.messages, theirs.messages);
    assert_eq!(ours.tools, theirs.tools);
    assert_eq!(ours.tool_choice, Some(ToolChoice::Required));
    assert_eq!(theirs.tool_choice, ours.tool_choice);
}

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
        ..ChatMessage::default()
    }
}

fn result(id: &str, content: &str) -> ChatMessage {
    ChatMessage {
        tool_call_id: Some(id.into()),
        ..message("tool", content)
    }
}

#[tokio::test]
async fn content_blocks_make_the_history_their_turns_say() {
    let note = "[An image was here, which this model cannot see.]";
    let text = |t: &str| json!({"type": "text", "text": t});
    let image = json!({"type": "image", "source": {"type": "url", "url": "http://x"}});
    let answer = |id: &str, content: Value| json!({"type": "tool_result", "tool_use_id": id, "content": content});
    for (messages, want) in [
        // An image is a note, in a user turn and in a tool result.
        (
            json!([{"role": "user", "content": [text("Look: "), image]}]),
            vec![message("user", &format!("Look: {note}"))],
        ),
        (
            json!([{"role": "user", "content": [answer("a", json!([image]))]}]),
            vec![result("a", note)],
        ),
        // Text beside tool results goes on the last one.
        (
            json!([{"role": "user", "content":
                [answer("a", json!("1")), answer("b", json!("2")), text("Go on."), image]}]),
            vec![result("a", "1"), result("b", &format!("2\n\nGo on.{note}"))],
        ),
        // A result without content, and text beside it.
        (
            json!([{"role": "user", "content":
                [{"type": "tool_result", "tool_use_id": "a"}, text("So?")]}]),
            vec![result("a", "So?")],
        ),
        // Consecutive turns of one role are one turn.
        (
            json!([{"role": "user", "content": [answer("a", json!("1"))]},
                   {"role": "user", "content": "Go on."}]),
            vec![result("a", "1\n\nGo on.")],
        ),
        (
            json!([{"role": "user", "content": "q"},
                   {"role": "assistant", "content": "a"},
                   {"role": "assistant", "content": "b"},
                   {"role": "user", "content": "c"},
                   {"role": "user", "content": "d"}]),
            vec![
                message("user", "q"),
                message("assistant", "a\nb"),
                message("user", "c\nd"),
            ],
        ),
        // The reasoning of two messages is parted as their text is.
        (
            json!([{"role": "user", "content": "q"},
                   {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]},
                   {"role": "assistant", "content": [{"type": "thinking", "thinking": "y"}]},
                   {"role": "user", "content": "r"}]),
            vec![
                message("user", "q"),
                ChatMessage {
                    reasoning_content: Some("x\ny".into()),
                    ..message("assistant", "")
                },
                message("user", "r"),
            ],
        ),
        // Nothing parts the blocks of one message.
        (
            json!([{"role": "user", "content": [text("a"), text("b")]},
                   {"role": "user", "content": [text("c"), text("d")]}]),
            vec![message("user", "ab\ncd")],
        ),
        // A system message stays where it is.
        (
            json!([{"role": "user", "content": "q"},
                   {"role": "system", "content": [text("s")]},
                   {"role": "user", "content": "r"}]),
            vec![
                message("user", "q"),
                message("system", "s"),
                message("user", "r"),
            ],
        ),
        (
            json!([{"role": "user", "content": []}]),
            vec![message("user", "")],
        ),
    ] {
        let seen = handed(MESSAGES, with_messages(messages.clone())).await;
        assert_eq!(seen.messages, format!("{want:?}"), "{messages}");
    }
}

fn user(content: &str) -> Value {
    json!({"role": "user", "content": content})
}

fn system(content: &str) -> Value {
    json!({"role": "system", "content": content})
}

/// A turn that answers a call, and one that makes it.
fn result_of(id: &str) -> Value {
    json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id}]})
}

fn call(id: &str) -> Value {
    json!({"role": "assistant",
           "content": [{"type": "tool_use", "id": id, "name": "f", "input": {}}]})
}

#[tokio::test]
async fn a_system_message_without_text_puts_nothing_in_the_prompt() {
    for empty in [system(""), json!({"role": "system", "content": []})] {
        let messages = json!([user("a"), empty, user("b")]);
        let seen = handed(MESSAGES, with_messages(messages)).await;
        let want = vec![message("user", "a\nb")];
        assert_eq!(seen.messages, format!("{want:?}"), "{empty}");
    }
}

#[tokio::test]
async fn a_turn_scoped_system_message_is_dropped_once_a_user_message_follows_it() {
    let scoped =
        |content: &str, at: &str| json!({"role": "system", "content": content, "clear_at": at});
    // A user message holding only a tool result counts.
    let messages = json!([
        user("q"),
        scoped("old", "next_user_message"),
        scoped("kept", "never"),
        call("a"),
        result_of("a"),
        scoped("new", "next_user_message"),
    ]);
    let seen = handed(MESSAGES, with_messages(messages)).await;
    assert!(!seen.messages.contains("\"old\""), "{}", seen.messages);
    for stays in ["\"kept\"", "\"new\""] {
        assert!(seen.messages.contains(stays), "{}", seen.messages);
    }
    // Dropped, it does not part the turns around it.
    let messages = json!([user("a"), scoped("gone", "next_user_message"), user("b")]);
    let seen = handed(MESSAGES, with_messages(messages)).await;
    assert_eq!(seen.messages, format!("{:?}", [message("user", "a\nb")]));
}

/// The effort of the reply is the last one to have started, which it does at a user turn with new
/// input.
#[tokio::test]
async fn a_system_message_sets_the_effort_from_a_user_turn_with_new_input_on() {
    let effort =
        |level: &str| json!({"role": "system", "content": [], "output_config": {"effort": level}});
    let said = json!({"role": "assistant", "content": "a"});
    for (messages, want) in [
        // Right after the turn, so for its reply.
        (vec![user("q"), effort("low")], Effort::Low),
        // Anywhere else, from the next such turn.
        (vec![effort("low"), user("q")], Effort::Low),
        (
            vec![user("q"), said.clone(), effort("low"), user("r")],
            Effort::Low,
        ),
        // Tool results are no new input: the level still waits.
        (
            vec![user("q"), call("a"), effort("low"), result_of("a")],
            Effort::High,
        ),
        (
            vec![user("q"), call("a"), result_of("a"), effort("low")],
            Effort::High,
        ),
        // It holds through a tool loop, and a later one replaces it.
        (
            vec![user("q"), effort("low"), call("a"), result_of("a")],
            Effort::Low,
        ),
        (
            vec![user("q"), effort("low"), said, user("r"), effort("max")],
            Effort::Max,
        ),
    ] {
        let request = json!({"model": "m", "max_tokens": 4, "messages": messages,
                             "output_config": {"effort": "high"}});
        let seen = handed(MESSAGES, request.to_string()).await;
        let thinking = seen.params.thinking.map(|ask| ask.thinking);
        let want = Thinking::On { effort: Some(want) };
        assert_eq!(thinking, Some(want), "{request}");
    }
}

#[tokio::test]
async fn the_message_fields_of_a_system_message_are_refused_by_name_where_they_do_not_fit() {
    for (turn, message) in [
        (
            json!({"role": "system", "content": "s", "clear_at": "later"}),
            "messages.1.clear_at: must be next_user_message or never",
        ),
        (
            json!({"role": "user", "content": "s", "clear_at": "never"}),
            "messages.1.clear_at: only a system message takes it",
        ),
        (
            json!({"role": "user", "content": "s", "output_config": {"effort": "low"}}),
            "messages.1.output_config: only a system message takes it",
        ),
        (
            json!({"role": "system", "content": "s", "clear_at": "next_user_message",
                   "output_config": {"effort": "low"}}),
            "messages.1.output_config: not permitted on a turn-scoped system message",
        ),
        (
            json!({"role": "system", "content": [], "output_config": {"format": {}}}),
            "messages.1.output_config.format: a system message sets the effort only",
        ),
        (
            json!({"role": "system", "content": [], "output_config": {"effort": "none"}}),
            "messages.1.output_config.effort: must be one of low, medium, high, xhigh, max",
        ),
        (
            json!({"role": "system", "content": [], "output_config": 1}),
            "messages.1.output_config: must be an object",
        ),
    ] {
        let request = with_messages(json!([user("q"), turn]));
        let (status, reply) = send(Script::default(), MESSAGES, request).await;
        assert_eq!(status, 400, "{reply}");
        assert_eq!(reply, error("invalid_request_error", message));
    }
}

/// A system message after it does not make an assistant message any less the last.
#[tokio::test]
async fn a_system_message_does_not_end_a_conversation_for_an_assistant_one() {
    let said = json!({"role": "assistant", "content": "("});
    let messages = json!([user("q"), said, system("s")]);
    let (status, reply) = send(Script::default(), MESSAGES, with_messages(messages)).await;
    assert_eq!(status, 400, "{reply}");
}

/// A call's result with `fields` added, as the history the generator is handed.
async fn result_with(fields: Value) -> (u16, Value, String) {
    let mut result = json!({"type": "tool_result", "tool_use_id": "a", "content": "r"});
    for (key, value) in fields.as_object().unwrap() {
        result[key] = value.clone();
    }
    let script = Script::default();
    let seen = script.seen.clone();
    let request = with_messages(json!([{"role": "user", "content": [result]}]));
    let (status, reply) = send(script, MESSAGES, request).await;
    let messages = seen
        .lock()
        .unwrap()
        .iter()
        .map(|s| s.messages.clone())
        .next();
    (status, reply, messages.unwrap_or_default())
}

#[tokio::test]
async fn a_failed_status_marks_a_result_as_is_error_does() {
    let (status, reply, messages) = result_with(json!({"status": "failed"})).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(messages, format!("{:?}", [result("a", "Error: r")]));
}

#[tokio::test]
async fn a_completed_status_leaves_a_result_as_it_is() {
    let (status, reply, messages) = result_with(json!({"status": "completed"})).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(messages, format!("{:?}", [result("a", "r")]));
}

/// The refusal of a result with `fields`.
async fn refused_result(fields: Value) -> Value {
    let (status, reply, _) = result_with(fields).await;
    assert_eq!(status, 400, "{reply}");
    reply
}

#[tokio::test]
async fn a_running_status_is_refused() {
    let message = "messages.0.content.0.status: a tool call that is still running is not \
                   supported by this server";
    assert_eq!(
        refused_result(json!({"status": "running"})).await,
        error("invalid_request_error", message)
    );
}

#[tokio::test]
async fn an_unknown_status_is_refused() {
    let message = "messages.0.content.0.status: must be completed or failed";
    for status in [json!("done"), json!(1)] {
        assert_eq!(
            refused_result(json!({"status": status})).await,
            error("invalid_request_error", message)
        );
    }
}

#[tokio::test]
async fn a_status_beside_is_error_is_refused() {
    let message = "messages.0.content.0.status: cannot be sent together with is_error";
    assert_eq!(
        refused_result(json!({"status": "failed", "is_error": false})).await,
        error("invalid_request_error", message)
    );
}

/// The count takes no `max_tokens`, so whatever one holds is not read.
#[tokio::test]
async fn a_count_does_not_read_max_tokens() {
    for max_tokens in ["-1", r#""x""#] {
        let request = body("").replace(":16,", &format!(":{max_tokens},"));
        let (status, reply) = send(Script::counting(11), COUNT, request).await;
        assert_eq!(status, 200, "{max_tokens}: {reply}");
    }
}

#[tokio::test]
async fn the_sampling_fields_reach_the_generator() {
    let extra = r#","temperature":0.5,"top_p":0.25,"top_k":7,"stop_sequences":["END"],
        "tools":[{"name":"f","input_schema":{}}],
        "tool_choice":{"type":"tool","name":"f","disable_parallel_tool_use":true}"#;
    let seen = handed(MESSAGES, body(extra)).await;
    assert_eq!(
        seen.params,
        GenParams {
            max_tokens: Some(16),
            temperature: Some(0.5),
            top_p: Some(0.25),
            top_k: Some(7),
            stop: vec!["END".into()],
            stop_outside_reasoning: true,
            single_tool_call: true,
            messages_api: true,
            ..GenParams::default()
        }
    );
    assert_eq!(seen.tool_choice, Some(ToolChoice::Function("f".into())));
}

#[tokio::test]
async fn each_tool_choice_is_its_chat_choice() {
    let tools = r#","tools":[{"name":"f","input_schema":{}}]"#;
    for (choice, want) in [
        ("null", None),
        (r#"{"type":"auto"}"#, Some(ToolChoice::Auto)),
        (r#"{"type":"any"}"#, Some(ToolChoice::Required)),
        (r#"{"type":"none"}"#, Some(ToolChoice::None)),
    ] {
        let extra = format!(r#"{tools},"tool_choice":{choice}"#);
        let seen = handed(MESSAGES, body(&extra)).await;
        assert_eq!(seen.tool_choice, want, "{choice}");
        assert!(!seen.params.single_tool_call);
    }
}

#[tokio::test]
async fn thinking_and_effort_ask_for_reasoning() {
    let asked = |thinking, field| Some(ThinkingAsk { thinking, field });
    let on = |effort| Thinking::On { effort };
    for (extra, want) in [
        ("", None),
        (r#","thinking":null,"output_config":{}"#, None),
        (
            r#","thinking":{"type":"enabled","budget_tokens":2048}"#,
            asked(on(None), "thinking"),
        ),
        (
            r#","thinking":{"type":"adaptive","display":"omitted"}"#,
            asked(on(None), "thinking"),
        ),
        (
            r#","thinking":{"type":"disabled"}"#,
            asked(Thinking::Off, "thinking"),
        ),
        (
            r#","thinking":{"type":"between_tools"}"#,
            asked(Thinking::Off, "thinking"),
        ),
        (
            r#","output_config":{"effort":"xhigh"}"#,
            asked(on(Some(Effort::Xhigh)), "output_config.effort"),
        ),
        (
            r#","thinking":{"type":"adaptive"},"output_config":{"effort":"low"}"#,
            asked(on(Some(Effort::Low)), "output_config.effort"),
        ),
        (
            r#","thinking":{"type":"disabled"},"output_config":{"effort":"high"}"#,
            asked(Thinking::Off, "thinking"),
        ),
    ] {
        let seen = handed(MESSAGES, body(extra)).await;
        assert_eq!(seen.params.thinking, want, "{extra}");
    }
}

#[tokio::test]
async fn an_output_format_is_a_response_format_with_its_schema() {
    let extra = r#","output_config":{"format":{"type":"json_schema","schema":{"type":"array"}}}"#;
    let seen = handed(MESSAGES, body(extra)).await;
    assert_eq!(
        seen.params.response_format,
        Some(ResponseFormat::JsonSchema(json!({"type": "array"})))
    );
}

/// What changes nothing in the reply is taken, the version headers included.
#[tokio::test]
async fn a_field_without_an_effect_is_accepted() {
    let extra = r#","metadata":{"user_id":"u"},"service_tier":"auto","speed":"fast",
        "inference_geo":"eu","cache_control":{"type":"ephemeral"},"stream":false,
        "context_management":{"edits":[]},"container":null,"mcp_servers":[],"seed":"x""#;
    let mut request = post(MESSAGES, body(extra));
    let headers = request.headers_mut();
    headers.insert("anthropic-version", "2026-10-21".parse().unwrap());
    headers.insert("anthropic-beta", "something-new".parse().unwrap());
    let reply = Reply::read(serving(Script::default()), request).await;
    assert_eq!(reply.status(), 200, "{}", reply.0);
}

#[tokio::test]
async fn what_the_server_cannot_give_is_refused_by_name() {
    let tool = r#""tools":[{"name":"f","input_schema":{}}]"#;
    let fields: &[(&str, &str)] = &[
        (
            r#","stop_sequences":"END""#,
            "stop_sequences: must be an array of strings",
        ),
        (
            r#","stop_sequences":[1]"#,
            "stop_sequences: must be an array of strings",
        ),
        (
            r#","stop_sequences":["a","b","c","d","e"]"#,
            "at most 4 stop sequences are supported, got 5",
        ),
        (
            r#","temperature":3"#,
            "temperature must be between 0 and 2, got 3",
        ),
        (r#","top_k":-1"#, "top_k must be >= 0, got -1"),
        (r#","top_k":"40""#, "top_k must be an integer, got \"40\""),
        (r#","top_k":40.5"#, "top_k must be an integer, got 40.5"),
        (r#","tools":{}"#, "tools: must be an array"),
        (
            r#","tools":[{"type":"web_search_20250305","name":"web_search"}]"#,
            "tools.0.type: the `web_search_20250305` tool is not supported by this server, \
             only tools with a name and an input_schema",
        ),
        (
            r#","tools":[{"input_schema":{}}]"#,
            "tools.0.name: must be a non-empty string",
        ),
        (
            r#","tools":[{"name":"f"}]"#,
            "tools.0.input_schema: must be an object",
        ),
        (
            r#","tools":[{"name":"f","input_schema":{},"description":1}]"#,
            "tools.0.description: must be a string",
        ),
        (
            r#","tool_choice":{"type":"any"}"#,
            "tool_choice \"any\" requires a non-empty `tools` array; none was supplied",
        ),
        (
            r#","tool_choice":{"type":"function"}"#,
            "tool_choice.type: must be auto, any, tool or none",
        ),
        (
            r#","tool_choice":{"type":"tool"}"#,
            "tool_choice.name: must be a non-empty string",
        ),
        (
            r#","tool_choice":{"type":"auto","disable_parallel_tool_use":1}"#,
            "tool_choice.disable_parallel_tool_use: must be true or false",
        ),
        (
            r#","container":"c""#,
            "unsupported parameter: container is not supported by this server",
        ),
        (
            r#","mcp_servers":[{}]"#,
            "unsupported parameter: mcp_servers is not supported by this server",
        ),
        (
            r#","thinking":{"type":"sometimes"}"#,
            "thinking.type: must be enabled, adaptive, disabled or between_tools",
        ),
        (r#","output_config":1"#, "output_config: must be an object"),
        (
            r#","output_config":{"effort":"minimal"}"#,
            "output_config.effort: must be one of low, medium, high, xhigh, max",
        ),
        (
            r#","output_config":{"format":{"type":"json_object"}}"#,
            "output_config.format: must be of type json_schema, with a schema object",
        ),
    ];
    for &(extra, message) in fields {
        let (status, reply) = send(Script::default(), MESSAGES, body(extra)).await;
        assert_eq!(status, 400, "{extra}: {reply}");
        assert_eq!(reply, error("invalid_request_error", message), "{extra}");
    }
    let unnamed = format!(r#",{tool},"tool_choice":{{"type":"tool","name":"g"}}"#);
    let (_, reply) = send(Script::default(), MESSAGES, body(&unnamed)).await;
    assert_eq!(
        reply,
        error(
            "invalid_request_error",
            "tool_choice \"g\" names no tool in `tools` (have: f)"
        )
    );
}

const DOCUMENT_NOTE: &str = "[A document was here, which this model cannot read.]";

/// Each block in a user turn and inside a tool result, with the text the model reads there.
#[tokio::test]
async fn a_document_or_search_result_is_read_as_text_in_a_turn_and_in_a_tool_result() {
    let image = "[An image was here, which this model cannot see.]";
    let text = |t: &str| json!({"type": "text", "text": t});
    let picture = json!({"type": "image", "source": {"type": "url", "url": "http://x"}});
    let document = |source: Value| json!({"type": "document", "source": source});
    let unread = format!("<document>\n{DOCUMENT_NOTE}\n</document>");
    for (block, want) in [
        (
            document(json!({"type": "text", "media_type": "text/plain", "data": "plain words"})),
            "<document>\nplain words\n</document>".to_owned(),
        ),
        (
            json!({"type": "document", "title": "Notes", "context": "From a test",
                   "source": {"type": "text", "media_type": "text/plain", "data": "body"}}),
            "<document>\ntitle: Notes\ncontext: From a test\nbody\n</document>".to_owned(),
        ),
        (
            json!({"type": "document", "title": null, "context": null,
                   "source": {"type": "content", "content": "as a string"}}),
            "<document>\nas a string\n</document>".to_owned(),
        ),
        (
            document(json!({"type": "content", "content": [text("a "), picture, text(" b")]})),
            format!("<document>\na {image} b\n</document>"),
        ),
        (
            document(
                json!({"type": "base64", "media_type": "application/pdf", "data": "JVBERg=="}),
            ),
            unread.clone(),
        ),
        (
            document(json!({"type": "url", "url": "http://x/a.pdf"})),
            unread.clone(),
        ),
        (
            json!({"type": "document", "title": "Report",
                   "source": {"type": "file", "file_id": "file_x"}}),
            format!("<document>\ntitle: Report\n{DOCUMENT_NOTE}\n</document>"),
        ),
        (
            json!({"type": "search_result", "source": "http://x/page", "title": "A page",
                   "content": [text("first "), text("second")]}),
            "<search_result>\ntitle: A page\nsource: http://x/page\nfirst second\n</search_result>"
                .to_owned(),
        ),
    ] {
        let turn = json!([{"role": "user", "content": [text("See: "), block, text(" Done.")]}]);
        let seen = handed(MESSAGES, with_messages(turn.clone())).await;
        let read = format!("See: {want} Done.");
        assert_eq!(
            seen.messages,
            format!("{:?}", [message("user", &read)]),
            "{turn}"
        );

        let answer = json!({"type": "tool_result", "tool_use_id": "a",
                            "content": [text("See: "), block, text(" Done.")]});
        let turn = json!([{"role": "user", "content": [answer]}]);
        let seen = handed(MESSAGES, with_messages(turn.clone())).await;
        assert_eq!(
            seen.messages,
            format!("{:?}", [result("a", &read)]),
            "{turn}"
        );
    }
}

/// The fault of each block is named under where it stands, in a turn and in a tool result.
#[tokio::test]
async fn a_malformed_document_or_search_result_is_refused_where_it_stands() {
    let document = |source: Value| json!({"type": "document", "source": source});
    let found = |content: Value| json!({"type": "search_result", "source": "s", "title": "t", "content": content});
    for (block, fault) in [
        (json!({"type": "document"}), ".source: must be an object"),
        (document(json!("text")), ".source: must be an object"),
        (document(json!({})), ".source.type: must be a string"),
        (
            document(json!({"type": "text"})),
            ".source.data: must be a string",
        ),
        (
            json!({"type": "document", "title": 1, "source": {"type": "url"}}),
            ".title: must be a string",
        ),
        (
            json!({"type": "document", "context": [], "source": {"type": "url"}}),
            ".context: must be a string",
        ),
        (
            document(json!({"type": "content"})),
            ".source.content: must be a string or an array of content blocks",
        ),
        (
            document(json!({"type": "content", "content": [{"type": "document"}]})),
            ".source.content.0: a `document` block is not supported in a document",
        ),
        (
            document(json!({"type": "content", "content": [{"type": "text"}]})),
            ".source.content.0.text: must be a string",
        ),
        (
            json!({"type": "search_result", "title": "t", "content": []}),
            ".source: must be a string",
        ),
        (
            json!({"type": "search_result", "source": "s", "content": []}),
            ".title: must be a string",
        ),
        (
            found(json!("words")),
            ".content: must be an array of text blocks",
        ),
        (
            found(json!([{"type": "image"}])),
            ".content.0: a `image` block is not supported here",
        ),
    ] {
        let answer = json!({"type": "tool_result", "tool_use_id": "a", "content": [block]});
        for (content, path) in [
            (&block, "messages.0.content.0"),
            (&answer, "messages.0.content.0.content.0"),
        ] {
            let request = with_messages(json!([{"role": "user", "content": [content]}]));
            let (status, reply) = send(Script::default(), MESSAGES, request).await;
            assert_eq!(status, 400, "{reply}");
            let message = format!("{path}{fault}");
            assert_eq!(reply, error("invalid_request_error", &message), "{content}");
        }
    }
}

#[tokio::test]
async fn a_block_of_an_unknown_kind_is_still_refused_in_a_turn_and_in_a_tool_result() {
    for (kind, in_result) in [("tool_reference", false), ("container_upload", true)] {
        let block = json!({"type": kind});
        let answer = json!({"type": "tool_result", "tool_use_id": "a", "content": [block]});
        let mut refused = vec![(
            &block,
            format!("messages.0.content.0: a `{kind}` block is not supported in this turn"),
        )];
        // A tool result takes a `tool_reference`.
        if in_result {
            refused.push((
                &answer,
                format!(
                    "messages.0.content.0.content.0: a `{kind}` block is not supported in a \
                     tool result"
                ),
            ));
        }
        for (content, message) in refused {
            let request = with_messages(json!([{"role": "user", "content": [content]}]));
            let (status, reply) = send(Script::default(), MESSAGES, request).await;
            assert_eq!(status, 400, "{reply}");
            assert_eq!(reply, error("invalid_request_error", &message));
        }
    }
}

/// A client resends the whole conversation, so a PDF read once is in every later turn.
#[tokio::test]
async fn a_conversation_that_read_a_pdf_is_answered_at_a_later_turn() {
    let conversation = json!([
        {"role": "user", "content": "Read the file."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a.pdf"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                {"type": "text", "text": "Read a.pdf"},
                {"type": "document", "source":
                    {"type": "base64", "media_type": "application/pdf", "data": "JVBERg=="}},
            ]},
        ]},
        {"role": "assistant", "content": "I cannot read it."},
        {"role": "user", "content": "Go on."},
    ]);
    let seen = handed(MESSAGES, with_messages(conversation)).await;
    let read = format!("Read a.pdf<document>\n{DOCUMENT_NOTE}\n</document>");
    assert!(
        seen.messages
            .contains(&format!("{:?}", result("toolu_1", &read))),
        "{}",
        seen.messages
    );
}

/// The `system` blocks and the text the generator gets of them, on both routes.
async fn system_is_read_as(system: Value, want: Option<&str>) {
    let request = json!({"model": "m", "max_tokens": 16, "system": system,
                         "messages": [{"role": "user", "content": "q"}]});
    let mut history = Vec::from_iter(want.map(|text| message("system", text)));
    history.push(message("user", "q"));
    for path in [MESSAGES, COUNT] {
        let seen = handed(path, request.to_string()).await;
        assert_eq!(seen.messages, format!("{history:?}"), "{path}: {request}");
    }
}

#[tokio::test]
async fn the_billing_line_of_system_is_not_in_the_prompt() {
    let text = |t: &str| json!({"type": "text", "text": t});
    let billing = text("x-anthropic-billing-header: cc_version=0.0.0; cc_entrypoint=test;");
    system_is_read_as(
        json!([billing, text("Be "), text("brief.")]),
        Some("Be brief."),
    )
    .await;
    system_is_read_as(json!([billing]), None).await;
    system_is_read_as(
        json!([text("Be "), billing, text("brief.")]),
        Some("Be brief."),
    )
    .await;
    let ended = text("x-anthropic-billing-header: cc_version=0.0.0;\n");
    system_is_read_as(json!([ended, text("Be brief.")]), Some("Be brief.")).await;
}

#[tokio::test]
async fn only_a_system_block_that_is_the_billing_line_is_left_out() {
    let text = |t: &str| json!({"type": "text", "text": t});
    for kept in [
        "Never send x-anthropic-billing-header: it is for billing.",
        "x-anthropic-billing-header: is a header.\nExplain it.",
    ] {
        system_is_read_as(json!([text(kept)]), Some(kept)).await;
    }
    // A string is the client's own prompt, not Claude Code's list of blocks.
    let whole = "x-anthropic-billing-header: cc_version=0.0.0;";
    system_is_read_as(json!(whole), Some(whole)).await;
}

#[tokio::test]
async fn content_the_prompt_cannot_hold_is_refused_where_it_stands() {
    let user = |content: Value| json!([{"role": "user", "content": content}]);
    let text = json!({"type": "text", "text": "t"});
    let answer = json!({"type": "tool_result", "tool_use_id": "a"});
    for (messages, message) in [
        (json!([]), "messages: at least one message is required"),
        (
            json!([{"role": "tool", "content": "x"}]),
            "messages.0.role: unknown role \"tool\"; expected user, assistant or system",
        ),
        (
            user(json!(1)),
            "messages.0.content: must be a string or an array of content blocks",
        ),
        (
            user(json!([{"text": "t"}])),
            "messages.0.content.0.type: a content block needs a string `type`",
        ),
        (
            user(json!([{"type": "text"}])),
            "messages.0.content.0.text: must be a string",
        ),
        (
            user(json!([text, {"type": "container_upload"}])),
            "messages.0.content.1: a `container_upload` block is not supported in this turn",
        ),
        (
            user(json!([{"type": "tool_use"}])),
            "messages.0.content.0: a `tool_use` block is not supported in this turn",
        ),
        (
            user(json!([text, answer])),
            "messages.0.content: tool_result blocks must come first in a user turn",
        ),
        (
            user(json!([{"type": "tool_result"}])),
            "messages.0.content.0.tool_use_id: must be a non-empty string",
        ),
        (
            user(json!([{"type": "tool_result", "tool_use_id": "a", "content": 1}])),
            "messages.0.content.0.content: must be a string or an array of content blocks",
        ),
        (
            user(json!([{"type": "tool_result", "tool_use_id": "a",
                         "content": [{"type": "tool_reference"}]}])),
            "messages.0.content.0.content.0.tool_name: must be a non-empty string",
        ),
        (
            user(json!([{"type": "tool_result", "tool_use_id": "a", "is_error": "yes"}])),
            "messages.0.content.0.is_error: must be true or false",
        ),
        (
            json!([{"role": "assistant", "content": [{"type": "image"}]},
                   {"role": "user", "content": "q"}]),
            "messages.0.content.0: a `image` block is not supported in this turn",
        ),
        (
            json!([{"role": "assistant",
                    "content": [{"type": "tool_use", "id": "a", "name": "f", "input": []}]},
                   {"role": "user", "content": "q"}]),
            "messages.0.content.0.input: must be an object",
        ),
        (
            json!([{"role": "system", "content": [{"type": "image"}]}]),
            "messages.0.content.0: a `image` block is not supported here",
        ),
        (
            json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "("}]),
            "messages: this server does not continue an assistant message; the conversation \
             must end with a user message",
        ),
        (
            json!([{"role": "system", "content": "s"}]),
            "messages: the conversation needs a user message",
        ),
        (
            json!([{"role": "system", "content": []}]),
            "messages: the conversation needs a user message",
        ),
    ] {
        let (status, reply) = send(Script::default(), MESSAGES, with_messages(messages)).await;
        assert_eq!(status, 400, "{reply}");
        assert_eq!(reply, error("invalid_request_error", message));
    }
    let (_, reply) = send(Script::default(), MESSAGES, body(r#","system":1"#)).await;
    assert_eq!(
        reply,
        error(
            "invalid_request_error",
            "system: must be a string or an array of text blocks"
        )
    );
}

#[tokio::test]
async fn a_reply_needs_a_token_budget() {
    let request = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    let (status, reply) = send(Script::default(), MESSAGES, request.into()).await;
    assert_eq!(status, 400);
    assert_eq!(
        reply,
        error("invalid_request_error", "max_tokens: field required")
    );
    let request = body("").replace(":16,", ":-1,");
    let (_, reply) = send(Script::default(), MESSAGES, request).await;
    assert_eq!(
        reply,
        error("invalid_request_error", "max_tokens must be >= 0, got -1")
    );
}

/// Clients shorten a conversation on the words `prompt is too long`.
#[tokio::test]
async fn a_prompt_that_does_not_fit_says_it_is_too_long() {
    let script = Script {
        prompt: Some(5000),
        ..Script::default()
    };
    let (status, reply) = send(script, MESSAGES, body("")).await;
    assert_eq!(status, 400);
    assert_eq!(
        reply,
        error(
            "invalid_request_error",
            "prompt is too long: 5000 tokens > 4096 maximum"
        )
    );
    let script = Script {
        end: Err(|| ContextLengthExceeded::reply_too_long("messages", 100, 90, 16, true).into()),
        ..Script::default()
    };
    let (status, reply) = send(script, MESSAGES, body("")).await;
    assert_eq!(status, 400);
    assert_eq!(
        reply,
        error(
            "invalid_request_error",
            "prompt is too long: 90 tokens and a reply of 16 > 100 maximum"
        )
    );
}

#[tokio::test]
async fn each_failure_has_anthropics_error_type() {
    for path in [MESSAGES, COUNT] {
        let (status, reply) = send(Script::default(), path, "{".into()).await;
        assert_eq!(status, 400, "{reply}");
        assert_eq!(reply["type"], "error");
        assert_eq!(reply["error"]["type"], "invalid_request_error");

        let untyped = Request::builder()
            .method("POST")
            .uri(path)
            .body(Body::from(body("")))
            .unwrap();
        let (status, reply) = parts(&Reply::read(serving(Script::default()), untyped).await);
        assert_eq!(status, 415, "{reply}");
        assert_eq!(reply["error"]["type"], "invalid_request_error");

        let script = Script {
            unready: Some("template broke"),
            ..Script::default()
        };
        let (status, reply) = send(script, path, body("")).await;
        assert_eq!(status, 500);
        assert_eq!(reply["error"]["type"], "api_error", "{reply}");
        assert!(!reply.to_string().contains("template broke"), "{reply}");

        let mut cfg = Config::default();
        cfg.serve.request_timeout_secs = 1;
        let state = AppState::new(Arc::new(Script::default()), "m", 1, Arc::new(cfg));
        let held = state.manager.models()[0].prepares.clone();
        let _held = held.acquire_owned().await.unwrap();
        let request = post(path, body(""));
        let (status, reply) = parts(&Reply::read(build_router(state), request).await);
        assert_eq!(status, 504);
        assert_eq!(reply["error"]["type"], "timeout_error", "{reply}");

        let state = AppState::new(
            Arc::new(Script::default()),
            "m",
            1,
            Arc::new(Config::default()),
        );
        state.manager.models()[0].prepares.close();
        let request = post(path, body(""));
        let (status, reply) = parts(&Reply::read(build_router(state), request).await);
        assert_eq!(status, 503);
        assert_eq!(reply["error"]["type"], "overloaded_error", "{reply}");
    }
}

/// A generator's refusal of the reply format is told under this API's name for it.
#[tokio::test]
async fn a_refused_format_is_named_as_output_config_format() {
    let script = Script {
        refuses: Some("response_format cannot be enforced"),
        ..Script::default()
    };
    let (status, reply) = send(script, MESSAGES, body("")).await;
    assert_eq!(status, 400);
    assert_eq!(
        reply,
        error(
            "invalid_request_error",
            "output_config.format: response_format cannot be enforced"
        )
    );
}

#[tokio::test]
async fn a_model_name_the_server_does_not_have_is_answered_by_the_default() {
    for path in [MESSAGES, COUNT] {
        let request = body("").replace(r#""model":"m""#, r#""model":"claude-x""#);
        let script = Script {
            prompt: Some(11),
            ..Script::default()
        };
        let (status, reply) = send(script, path, request).await;
        assert_eq!(status, 200, "{reply}");
        // The reply names the model that answered; a count names none.
        let model = (path == MESSAGES).then_some("m");
        assert_eq!(reply["model"].as_str(), model, "{reply}");
    }
}

#[tokio::test]
async fn a_count_answers_the_prompts_tokens_without_generating() {
    // No budget is sent, and a prompt over the context is counted like any other.
    let request = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
    for tokens in [11, 5000] {
        let script = Script {
            prompt: Some(tokens),
            ..Script::default()
        };
        let seen = script.seen.clone();
        let (status, reply) = send(script, COUNT, request.into()).await;
        assert_eq!(status, 200, "{reply}");
        assert_eq!(reply, json!({"input_tokens": tokens}));
        let calls: Vec<_> = seen.lock().unwrap().iter().map(|s| s.call).collect();
        assert_eq!(calls, ["prepare"]);
    }
}

#[tokio::test]
async fn a_backend_that_cannot_count_is_a_server_error() {
    let (status, reply) = send(Script::default(), COUNT, body("")).await;
    assert_eq!(status, 500);
    assert_eq!(reply["error"]["type"], "api_error", "{reply}");
}

/// A count generates nothing: it is a request answered, not one its client left.
#[tokio::test]
async fn a_count_is_counted_as_answered_or_failed() {
    let answered = Counted {
        ok: 1.0,
        prompt_tokens: 0.0,
        cached_tokens: 0.0,
        generated_tokens: 0.0,
        ..Counted::OK
    };
    for (prompt, want) in [(Some(11), answered), (None, Counted::FAILED)] {
        let script = Script {
            prompt,
            ..Script::default()
        };
        let state = AppState::new(Arc::new(script), "m", 1, Arc::new(Config::default()));
        let router = build_router(state.clone());
        Reply::read(router.clone(), post(COUNT, body(""))).await;
        assert_eq!(Counted::read(router).await, want, "{prompt:?}");
        let window = state.stats.drain(Duration::from_secs(1));
        assert_eq!((window.completed, window.cancelled), (1, 0), "{prompt:?}");
    }
}

/// A client tool that takes a string `id`, described as `about`.
fn tool(name: &str, about: &str) -> Value {
    json!({"name": name, "description": about,
           "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}})
}

/// `tool` as one left out of the prompt until it is referenced.
fn deferred(mut tool: Value) -> Value {
    tool["defer_loading"] = true.into();
    tool
}

/// Tools of which a deferred one stands between two others, and one more after them.
fn searchable_tools() -> Value {
    json!([
        tool("find", "Finds tools."),
        deferred(tool("open", "Opens.")),
        tool("read", "Reads."),
        deferred(tool("send", "Sends.")),
    ])
}

fn reference(name: &str) -> Value {
    json!({"type": "tool_reference", "tool_name": name})
}

/// A conversation whose tool search was answered with `content`.
fn searched(content: Value) -> Value {
    json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "find", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "content": content},
        ]},
    ])
}

fn with_tools(tools: Value, messages: Value) -> String {
    json!({"model": "m", "max_tokens": 16, "tools": tools, "messages": messages}).to_string()
}

/// The names in the `tools` the generator was handed, and those of them the prompt lists.
fn names(seen: &Seen) -> (Vec<String>, Vec<String>) {
    let all: Value = serde_json::from_str(&seen.tools).expect("a tools array");
    let listed = seen.params.prompt_tools(Some(&all)).expect("tools");
    let of = |tools: &Value| {
        let tools = tools.as_array().expect("an array").iter();
        tools
            .map(|t| t["function"]["name"].as_str().expect("a name").to_owned())
            .collect()
    };
    (of(&all), of(&listed))
}

#[tokio::test]
async fn a_deferred_tool_is_neither_listed_nor_callable_before_it_is_referenced() {
    let question = json!([{"role": "user", "content": "q"}]);
    for path in [MESSAGES, COUNT] {
        let seen = handed(path, with_tools(searchable_tools(), question.clone())).await;
        let (callable, listed) = names(&seen);
        assert_eq!(callable, ["find", "read"], "{path}");
        assert_eq!(listed, ["find", "read"], "{path}");
    }
}

#[tokio::test]
async fn a_referenced_tool_is_callable_and_not_listed() {
    let messages = searched(json!([reference("open")]));
    for path in [MESSAGES, COUNT] {
        let seen = handed(path, with_tools(searchable_tools(), messages.clone())).await;
        let (callable, listed) = names(&seen);
        assert_eq!(callable, ["find", "open", "read"], "{path}");
        assert_eq!(listed, ["find", "read"], "{path}");
    }
}

#[tokio::test]
async fn a_tool_reference_is_read_as_the_definition_of_the_tool_it_names() {
    let line = |name: &str, about: &str| {
        format!(
            "<function>{{\"description\":\"{about}\",\"name\":\"{name}\",\"parameters\":\
             {{\"type\":\"object\",\"properties\":{{\"id\":{{\"type\":\"string\"}}}}}}}}</function>"
        )
    };
    let text = |t: &str| json!({"type": "text", "text": t});
    let gone = "x".repeat(300);
    let content = json!([
        reference("send"),
        reference("open"),
        text("and"),
        reference("read"),
        reference("gone"),
        text("then"),
        reference(&gone),
    ]);
    let want = format!(
        "<functions>\n{}\n{}\n</functions>and<functions>\n{}\n</functions>\n[The tool \"gone\" \
         is not available.]then[The tool {:?} is not available.]",
        line("send", "Sends."),
        line("open", "Opens."),
        line("read", "Reads."),
        &gone[..64],
    );
    let seen = handed(MESSAGES, with_tools(searchable_tools(), searched(content))).await;
    assert!(
        seen.messages.contains(&format!("{:?}", result("a", &want))),
        "{}",
        seen.messages
    );
    // A request without tools has none to define.
    let seen = handed(
        MESSAGES,
        with_messages(searched(json!([reference("open")]))),
    )
    .await;
    let want = "[The tool \"open\" is not available.]";
    assert!(
        seen.messages.contains(&format!("{:?}", result("a", want))),
        "{}",
        seen.messages
    );
}

/// The content of the tool results `seen` holds, in order.
fn results(seen: &Seen) -> Vec<&str> {
    let tool = seen
        .messages
        .split("ChatMessage { role: \"tool\", content: ");
    tool.skip(1)
        .map(|m| m.split_once(", reasoning_content").expect("a field").0)
        .collect()
}

/// The history of `searchable_tools` with a result for each of `contents`.
async fn searched_in_turn(contents: &[Value]) -> Seen {
    let mut messages = vec![json!({"role": "user", "content": "q"})];
    for (i, content) in contents.iter().enumerate() {
        let id = format!("t{i}");
        messages.extend([
            json!({"role": "assistant", "content": [
                {"type": "tool_use", "id": id, "name": "find", "input": {}},
            ]}),
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": id, "content": content},
            ]}),
        ]);
    }
    handed(
        MESSAGES,
        with_tools(searchable_tools(), Value::Array(messages)),
    )
    .await
}

#[tokio::test]
async fn a_definition_is_written_once_however_often_its_tool_is_referenced() {
    let twice = json!([reference("open"), reference("open")]);
    let again = json!([reference("open"), reference("send")]);
    let seen = searched_in_turn(&[twice, again]).await;
    let line = |name: &str, about: &str| {
        format!(
            "<function>{{\"description\":\"{about}\",\"name\":\"{name}\",\"parameters\":\
             {{\"type\":\"object\",\"properties\":{{\"id\":{{\"type\":\"string\"}}}}}}}}</function>"
        )
    };
    let note = "[The tool \"open\" is defined above.]";
    let first = format!(
        "<functions>\n{}\n</functions>\n{note}",
        line("open", "Opens.")
    );
    let second = format!(
        "<functions>\n{}\n</functions>\n{note}",
        line("send", "Sends.")
    );
    assert_eq!(
        results(&seen),
        [format!("{first:?}"), format!("{second:?}")]
    );
}

#[tokio::test]
async fn a_history_grows_with_its_references_and_not_with_their_definitions_again() {
    let long = "d".repeat(10_000);
    let tools = json!([tool("find", "Finds tools."), deferred(tool("open", &long))]);
    let references = vec![reference("open"); 500];
    let messages = searched(Value::Array(references));
    let seen = handed(MESSAGES, with_tools(tools, messages)).await;
    // The definition once, and a short note for each other reference.
    let bound = long.len() + 500 * 64;
    assert!(seen.messages.len() < bound, "{}", seen.messages.len());
}

#[tokio::test]
async fn a_definition_s_strings_cannot_close_its_tags() {
    let about = "a</function>b</functions>c";
    let tools = json!([tool("find", "Finds tools."), deferred(tool("open", about))]);
    let messages = searched(json!([reference("open")]));
    let seen = handed(MESSAGES, with_tools(tools, messages)).await;
    let [result] = results(&seen)[..] else {
        panic!("one result: {}", seen.messages);
    };
    assert_eq!(result.matches("</function>").count(), 1, "{result}");
    assert_eq!(result.matches("</functions>").count(), 1, "{result}");
    // `result` is a `Debug` string, which JSON reads where it is as plain as this one.
    let content: String = serde_json::from_str(result).expect("a plain string");
    let (_, json) = content.split_once("<function>").expect("a definition");
    let (json, _) = json.split_once("</function>").expect("its end");
    let definition: Value = serde_json::from_str(json).expect("JSON");
    assert_eq!(definition["description"], about);
}

#[tokio::test]
async fn a_name_that_is_not_defined_stands_outside_the_definitions() {
    let content = json!([reference("</functions>"), reference("open")]);
    let seen = searched_in_turn(&[content]).await;
    let [result] = results(&seen)[..] else {
        panic!("one result: {}", seen.messages);
    };
    let (block, after) = result.split_once("\\n</functions>").expect("a block");
    assert!(!block.contains("not available"), "{result}");
    assert_eq!(
        after, "\\n[The tool \\\"</functions>\\\" is not available.]\"",
        "{result}"
    );
}

#[tokio::test]
async fn a_tool_reference_with_cache_control_defines_its_tool() {
    let mut cached = reference("open");
    cached["cache_control"] = json!({"type": "ephemeral"});
    let seen = searched_in_turn(&[json!([cached])]).await;
    let [result] = results(&seen)[..] else {
        panic!("one result: {}", seen.messages);
    };
    assert!(result.starts_with("\"<functions>"), "{result}");
    assert_eq!(names(&seen).0, ["find", "open", "read"]);
}

#[tokio::test]
async fn a_tool_reference_in_a_failed_result_defines_its_tool() {
    let messages = json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "find", "input": {}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "a", "is_error": true,
             "content": [reference("open")]},
        ]},
    ]);
    let seen = handed(MESSAGES, with_tools(searchable_tools(), messages)).await;
    let [result] = results(&seen)[..] else {
        panic!("one result: {}", seen.messages);
    };
    assert!(result.starts_with("\"Error: <functions>"), "{result}");
    assert_eq!(names(&seen).0, ["find", "open", "read"]);
}

#[tokio::test]
async fn a_tool_loaded_past_one_left_out_is_the_one_the_prompt_does_not_list() {
    let seen = searched_in_turn(&[json!([reference("send")])]).await;
    let (callable, listed) = names(&seen);
    assert_eq!(callable, ["find", "read", "send"]);
    assert_eq!(listed, ["find", "read"]);
}

#[tokio::test]
async fn each_of_the_loaded_tools_is_left_off_the_list() {
    let tools = json!([
        tool("find", "Finds tools."),
        deferred(tool("never", "Never.")),
        deferred(tool("open", "Opens.")),
        tool("read", "Reads."),
        deferred(tool("send", "Sends.")),
    ]);
    let messages = searched(json!([reference("send"), reference("open")]));
    let seen = handed(MESSAGES, with_tools(tools, messages)).await;
    let (callable, listed) = names(&seen);
    assert_eq!(callable, ["find", "open", "read", "send"]);
    assert_eq!(listed, ["find", "read"]);
}

#[tokio::test]
async fn a_forced_name_that_a_listed_tool_has_is_not_refused_for_a_deferred_one() {
    let tools = json!([tool("open", "Opens."), deferred(tool("open", "Opens too.")),]);
    let request = json!({"model": "m", "max_tokens": 16, "tools": tools,
        "tool_choice": {"type": "tool", "name": "open"},
        "messages": [{"role": "user", "content": "q"}]});
    let seen = handed(MESSAGES, request.to_string()).await;
    assert_eq!(seen.tool_choice, Some(ToolChoice::Function("open".into())));
}

#[tokio::test]
async fn a_malformed_tool_reference_is_refused_where_it_stands() {
    for reference in [
        json!({"type": "tool_reference"}),
        json!({"type": "tool_reference", "tool_name": 1}),
        json!({"type": "tool_reference", "tool_name": ""}),
    ] {
        let request = with_messages(searched(json!([reference])));
        let (status, reply) = send(Script::default(), MESSAGES, request).await;
        assert_eq!(status, 400, "{reply}");
        let message = "messages.2.content.0.content.0.tool_name: must be a non-empty string";
        assert_eq!(
            reply,
            error("invalid_request_error", message),
            "{reference}"
        );
    }
}

#[tokio::test]
async fn a_forced_choice_of_a_deferred_tool_is_refused_until_it_is_referenced() {
    let request = |messages: Value| {
        json!({"model": "m", "max_tokens": 16, "tools": searchable_tools(),
               "tool_choice": {"type": "tool", "name": "open"}, "messages": messages})
        .to_string()
    };
    let question = json!([{"role": "user", "content": "q"}]);
    let (status, reply) = send(Script::default(), MESSAGES, request(question)).await;
    assert_eq!(status, 400, "{reply}");
    let message = "tool_choice.name: \"open\" is a deferred tool that no tool_reference has loaded";
    assert_eq!(reply, error("invalid_request_error", message));
    let loaded = searched(json!([reference("open")]));
    let seen = handed(MESSAGES, request(loaded)).await;
    assert_eq!(seen.tool_choice, Some(ToolChoice::Function("open".into())));
}

#[tokio::test]
async fn a_request_whose_tools_are_all_deferred_is_refused() {
    let tools = json!([deferred(tool("open", "Opens."))]);
    let question = json!([{"role": "user", "content": "q"}]);
    for path in [MESSAGES, COUNT] {
        let request = with_tools(tools.clone(), question.clone());
        let (status, reply) = send(Script::default(), path, request).await;
        assert_eq!(status, 400, "{reply}");
        let message = "tools: at least one tool must not set defer_loading";
        assert_eq!(reply, error("invalid_request_error", message), "{path}");
    }
    // No tools are not all deferred.
    let request = with_tools(json!([]), question);
    let (status, reply) = send(Script::default(), MESSAGES, request).await;
    assert_eq!(status, 200, "{reply}");
}

#[tokio::test]
async fn a_defer_loading_that_is_no_boolean_is_refused() {
    let mut odd = tool("open", "Opens.");
    odd["defer_loading"] = "yes".into();
    let question = json!([{"role": "user", "content": "q"}]);
    let request = with_tools(json!([tool("find", "Finds tools."), odd]), question);
    let (status, reply) = send(Script::default(), MESSAGES, request).await;
    assert_eq!(status, 400, "{reply}");
    let message = "tools.1.defer_loading: must be true or false";
    assert_eq!(reply, error("invalid_request_error", message));
}
