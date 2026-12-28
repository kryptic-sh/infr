//! Serving a model that speaks harmony, gpt-oss: its template, and replies as the stream decodes
//! them, each marker as its character.

use super::*;
use crate::cmd::serve::messages_tests::{answered, joined, post, tool_search_turns};
use infr_chat::{Delta, Marker};

/// gpt-oss's own template.
const TEMPLATE: &str =
    include_str!("../../../../infr-chat/tests/fixtures/gpt_oss_chat_template.jinja");

const START: &str = "\u{FDD5}";
const END: &str = "\u{FDD6}";
const CHANNEL: &str = "\u{FDD7}";
const MESSAGE: &str = "\u{FDD8}";
const CONSTRAIN: &str = "\u{FDD9}";

/// A backend of gpt-oss's replying `reply`.
fn backend(reply: &[&'static str]) -> ScriptBackend {
    let gguf = chat_gguf_with_tokens(
        TEMPLATE,
        &[
            "<|start|>",
            "<|end|>",
            "<|channel|>",
            "<|message|>",
            "<|constrain|>",
            "<|return|>",
            "<|call|>",
        ],
    );
    ScriptBackend::over(gguf, true, reply)
}

/// Reasoning `why stop` then the answer `Paris stop`.
const ANSWER: &[&str] = &[
    CHANNEL,
    "analysis",
    MESSAGE,
    "why stop",
    END,
    START,
    "assistant",
    CHANNEL,
    "final",
    MESSAGE,
    "Paris stop",
];

const CALL: &[&str] = &[
    CHANNEL,
    "analysis",
    MESSAGE,
    "need it",
    END,
    START,
    "assistant",
    CHANNEL,
    "commentary to=functions.get_weather ",
    CONSTRAIN,
    "json",
    MESSAGE,
    "{\"city\": \"Oslo\"}",
];

/// The reasoning, content and calls of one turn of `be`.
fn read(
    be: &ScriptBackend,
    tools: Option<&serde_json::Value>,
    choice: Option<infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> (
    String,
    String,
    Vec<(String, String)>,
    infr_server::ChatOutcome,
) {
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let outcome = run_chat(
        be,
        &user_hi(),
        tools,
        choice.as_ref(),
        params,
        &Default::default(),
        &mut |d| match d {
            Delta::Reasoning(t) => reasoning.push_str(&t),
            Delta::Content(t) => content.push_str(&t),
            Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
            Delta::Logprob(_) => {}
        },
    )
    .expect("a reply");
    for part in [&reasoning, &content] {
        assert!(
            part.chars().all(|c| Marker::from_char(c).is_none()),
            "{part:?}"
        );
    }
    (reasoning, content, calls, outcome)
}

fn prompt(be: &ScriptBackend) -> String {
    be.prompts.lock().unwrap().last().expect("a prompt").clone()
}

#[test]
fn a_reply_is_split_by_its_channels_and_counts_its_reasoning() {
    let be = backend(ANSWER);
    let (reasoning, content, calls, outcome) = read(&be, None, None, &params_with(None));
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        ("why stop", "Paris stop")
    );
    assert!(calls.is_empty());
    assert_eq!(outcome.reasoning_tokens, 1);
    assert!(prompt(&be).contains("Reasoning: medium"), "{}", prompt(&be));
    assert!(prompt(&be).ends_with("<|start|>assistant"));
}

#[test]
fn a_call_is_read_from_the_commentary_channel() {
    let be = backend(CALL);
    let (reasoning, content, calls, _) =
        read(&be, Some(&weather_tools()), None, &params_with(None));
    assert_eq!((reasoning.as_str(), content.as_str()), ("need it", ""));
    assert_eq!(calls, [("get_weather".into(), r#"{"city":"Oslo"}"#.into())]);
}

/// A stop sequence never fires on a header's words, and reads the reasoning unless the request
/// says otherwise.
#[test]
fn stop_sequences_read_the_text_and_not_the_headers() {
    let stopped = |stop: &str, outside: bool| {
        let be = backend(ANSWER);
        let params = infr_server::GenParams {
            stop: vec![stop.into()],
            stop_outside_reasoning: outside,
            ..Default::default()
        };
        let (reasoning, content, _, outcome) = read(&be, None, None, &params);
        (reasoning, content, outcome.finish)
    };
    use infr_server::Finish::{Stop, StopSequence};
    for header in ["analysis", "final", "assistant"] {
        assert_eq!(
            stopped(header, false),
            ("why stop".into(), "Paris stop".into(), Stop),
            "{header}"
        );
    }
    assert_eq!(
        stopped("stop", false),
        ("why ".into(), "".into(), StopSequence(0))
    );
    assert_eq!(
        stopped("stop", true),
        ("why stop".into(), "Paris ".into(), StopSequence(0))
    );
}

#[test]
fn a_forced_call_is_primed_past_the_name_s_prefix() {
    let be = backend(&[
        "get_weather ",
        CONSTRAIN,
        "json",
        MESSAGE,
        "{\"city\": \"Oslo\"}",
    ]);
    let (_, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        Some(infr_chat::ToolChoice::Required),
        &params_with(None),
    );
    assert_eq!(content, "");
    assert_eq!(calls, [("get_weather".into(), r#"{"city":"Oslo"}"#.into())]);
    assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
    assert!(
        prompt(&be).ends_with("<|start|>assistant<|channel|>commentary to=functions."),
        "{}",
        prompt(&be)
    );
}

#[test]
fn a_json_reply_is_the_final_channel_s_body() {
    let format = infr_server::ResponseFormat::JsonObject;
    let be = backend(&["{\"a\"", ": 1}"]);
    let (reasoning, content, calls, _) = read(&be, None, None, &params_with(Some(format.clone())));
    assert_eq!((reasoning.as_str(), content.as_str()), ("", "{\"a\": 1}"));
    assert!(calls.is_empty());
    assert!(prompt(&be).ends_with("<|start|>assistant<|channel|>final<|message|>"));

    // With callable tools the grammar writes the header itself.
    let be = backend(&[CHANNEL, "final", MESSAGE, "{\"a\": 1}"]);
    let (_, content, calls, _) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(format.clone())),
    );
    assert_eq!(content, "{\"a\": 1}");
    assert!(calls.is_empty());
    assert!(
        prompt(&be).ends_with("<|start|>assistant"),
        "{}",
        prompt(&be)
    );

    let be = backend(&CALL[7..]);
    let (_, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(format.clone())),
    );
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);

    // Cut off inside the call's arguments.
    let be = backend(&[
        CHANNEL,
        "commentary to=functions.get_weather",
        MESSAGE,
        "{\"ci",
    ]);
    let (reasoning, content, calls, _) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(format)),
    );
    assert_eq!((reasoning.as_str(), content.as_str()), ("{\"ci", ""));
    assert!(calls.is_empty());
}

#[test]
fn a_completion_shows_no_marker() {
    let be = backend(ANSWER);
    let mut text = String::new();
    run_completion(
        &be,
        "p",
        &params_with(None),
        &Default::default(),
        &mut |t| text.push_str(t),
        None,
    )
    .expect("a completion");
    assert!(
        text.chars().all(|c| Marker::from_char(c).is_none()),
        "{text:?}"
    );
}

/// The tokens of a stop sequence cut off inside the reasoning were reasoning.
#[test]
fn a_stop_inside_the_reasoning_counts_its_tokens() {
    let be = backend(&[CHANNEL, "analysis", MESSAGE, "why ", "st", "op"]);
    let params = infr_server::GenParams {
        stop: vec!["stop".into()],
        ..Default::default()
    };
    let (reasoning, _, _, outcome) = read(&be, None, None, &params);
    assert_eq!(reasoning, "why ");
    assert_eq!(outcome.reasoning_tokens, 3);
}

/// A call with an empty body is made where the model ended the reply, not where it was cut.
#[test]
fn an_empty_call_is_made_only_by_a_reply_that_ended() {
    const REPLY: &[&str] = &[CHANNEL, "commentary to=functions.get_weather", MESSAGE];
    let calls = |be: ScriptBackend, max| {
        let params = infr_server::GenParams {
            max_tokens: Some(max),
            ..Default::default()
        };
        read(&be, Some(&weather_tools()), None, &params).2
    };
    assert_eq!(
        calls(backend(REPLY), 64),
        [("get_weather".to_owned(), "{}".to_owned())]
    );
    let cut = calls(backend(REPLY).cut_off(), 3);
    assert!(cut.is_empty(), "{cut:?}");
    // Cut with its budget unused, as by a deadline or a hang-up.
    let cut = calls(backend(REPLY).cut_off(), 64);
    assert!(cut.is_empty(), "{cut:?}");

    // A grammar writes the arguments, `{}` included, so a held reply without them was cut.
    let tools = weather_tools();
    let forced = backend(&["get_weather", MESSAGE]).cut_off();
    let choice = Some(infr_chat::ToolChoice::Required);
    let params = infr_server::GenParams {
        max_tokens: Some(2),
        ..Default::default()
    };
    let (_, _, calls, _) = read(&forced, Some(&tools), choice, &params);
    assert!(calls.is_empty(), "{calls:?}");
    let params = infr_server::GenParams {
        max_tokens: Some(3),
        ..params_with(Some(infr_server::ResponseFormat::JsonObject))
    };
    let json = backend(REPLY).cut_off();
    let (_, _, calls, _) = read(&json, Some(&tools), None, &params);
    assert!(calls.is_empty(), "{calls:?}");
}

/// A long declared name leaves a call's header a header to the stop sequences too.
#[test]
fn stop_sequences_skip_the_header_of_a_long_named_call() {
    // Its end lies past the bound of a header alone.
    let name = "n".repeat(300) + "zzz";
    let header: &str = Box::leak(format!("commentary to=functions.{name} ").into_boxed_str());
    let tools = serde_json::json!([{"type": "function", "function": {"name": name}}]);
    let be = backend(&[CHANNEL, header, CONSTRAIN, "json", MESSAGE, "{}"]);
    let params = infr_server::GenParams {
        stop: vec!["zzz".into()],
        ..params_with(Some(infr_server::ResponseFormat::JsonObject))
    };
    let (_, content, calls, _) = read(&be, Some(&tools), None, &params);
    assert_eq!(content, "");
    assert_eq!(calls, [(name, "{}".to_owned())]);
}

/// With no tool callable a long-named call is still a header and its arguments: in neither
/// place is it text, and no stop sequence reads the name.
#[test]
fn a_long_named_call_is_a_header_with_no_tool_callable() {
    // Its end lies past the bound of a header alone.
    let name = "n".repeat(300) + "zzz";
    let tools = serde_json::json!([{"type": "function", "function": {"name": name}}]);
    let in_channel: &str = Box::leak(format!("commentary to=functions.{name} ").into_boxed_str());
    let in_role: &str = Box::leak(format!(" to=functions.{name}").into_boxed_str());
    let replies: [&[&'static str]; 2] = [
        &[CHANNEL, in_channel, CONSTRAIN, "json", MESSAGE, "{}"],
        &[
            in_role,
            CHANNEL,
            "commentary ",
            CONSTRAIN,
            "json",
            MESSAGE,
            "{}",
        ],
    ];
    let params = infr_server::GenParams {
        stop: vec!["zzz".into()],
        ..Default::default()
    };
    for reply in replies {
        let none = Some(infr_chat::ToolChoice::None);
        let (reasoning, content, calls, outcome) =
            read(&backend(reply), Some(&tools), none, &params);
        assert_eq!((reasoning.as_str(), content.as_str()), ("{}", ""));
        assert!(calls.is_empty());
        assert_eq!(outcome.finish, infr_server::Finish::Stop);
    }
}

/// The template leaves a later system message out, so the Messages route folds it into the turn
/// beside it.
#[tokio::test(flavor = "multi_thread")]
async fn a_later_system_message_reaches_the_prompt_on_the_messages_route() {
    let body = r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"},
        {"role":"system","content":"LATER-NOTE"}]}"#;
    let sent = async |path| {
        let be = backend(ANSWER);
        let prompts = be.prompts.clone();
        let (status, reply) = post(be, path, body).await;
        assert_eq!(status, 200, "{reply}");
        prompts.lock().unwrap().last().expect("a prompt").clone()
    };
    let folded = sent("/v1/messages").await;
    assert!(
        folded.contains("<|start|>user<|message|>hi\n\n<system>\nLATER-NOTE\n</system><|end|>"),
        "{folded}"
    );
    let chat = sent("/v1/chat/completions").await;
    assert!(!chat.contains("LATER-NOTE"), "{chat}");
}

/// The same holds for a `response_format` reply, whose header the prompt or the grammar wrote.
#[test]
fn a_constrained_reply_stops_on_its_body_alone() {
    let format = infr_server::ResponseFormat::JsonObject;
    let stopped = |reply: &[&'static str], tools: bool| {
        let be = backend(reply);
        let params = infr_server::GenParams {
            stop: vec!["final".into()],
            ..params_with(Some(format.clone()))
        };
        let tools = tools.then(weather_tools);
        let (_, content, _, outcome) = read(&be, tools.as_ref(), None, &params);
        (content, outcome.finish)
    };
    use infr_server::Finish::Stop;
    let whole = "{\"a\": 1}";
    assert_eq!(stopped(&[whole], false), (whole.into(), Stop));
    assert_eq!(
        stopped(&[CHANNEL, "final", MESSAGE, whole], true),
        (whole.into(), Stop)
    );
}

/// `reasoning_effort` reaches the template, and `none` is refused: it has no switch.
#[tokio::test(flavor = "multi_thread")]
async fn the_request_s_effort_is_told_the_template() {
    for effort in ["low", "medium", "high"] {
        let be = backend(ANSWER);
        let body = format!(
            r#"{{"model":"m","reasoning_effort":"{effort}","messages":[{{"role":"user","content":"hi"}}]}}"#
        );
        let prompts = be.prompts.clone();
        let (status, reply) = post(be, "/v1/chat/completions", &body).await;
        let sent = prompts.lock().unwrap().last().expect("a prompt").clone();
        assert!(sent.contains(&format!("Reasoning: {effort}")), "{sent}");
        assert_eq!(status, 200, "{reply}");
        assert_eq!(
            reply["choices"][0]["message"]["reasoning_content"],
            "why stop"
        );
    }
    let body =
        r#"{"model":"m","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}"#;
    let (status, reply) = post(backend(ANSWER), "/v1/chat/completions", body).await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["param"], "reasoning_effort", "{reply}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_messages_reply_has_thinking_text_and_tool_use_blocks() {
    let tool = r#"{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}"#;
    let body = format!(
        r#"{{"model":"m","max_tokens":64,"messages":[{{"role":"user","content":"hi"}}],"tools":[{tool}]}}"#
    );
    let (status, reply) = post(backend(CALL), "/v1/messages", &body).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["stop_reason"], "tool_use", "{reply}");
    assert_eq!(reply["content"][0]["thinking"], "need it", "{reply}");
    assert_eq!(reply["content"][1]["name"], "get_weather", "{reply}");
    assert_eq!(reply["content"][1]["input"]["city"], "Oslo", "{reply}");

    let body = r#"{"model":"m","max_tokens":64,"stop_sequences":["stop"],"stream":true,
        "messages":[{"role":"user","content":"hi"}]}"#;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let port = listener.local_addr().expect("a local addr").port();
    let server = tokio::spawn(infr_server::serve_listener(
        Arc::new(crate::cmd::serve::thinking_tests::Scripted(backend(ANSWER))),
        "m".into(),
        listener,
        1,
        Arc::new(Config::default()),
    ));
    let (status, out) = http_post(port, "/v1/messages", body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let (_, content, end) = joined(&out);
    assert_eq!(content[0]["thinking"], "why stop", "{out}");
    assert_eq!(content[1]["text"], "Paris ", "{out}");
    assert_eq!(end["delta"]["stop_reason"], "stop_sequence", "{out}");
    assert!(!out.contains("analysis") && !out.contains("<|"), "{out}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_stream_carries_reasoning_content_and_calls_apart() {
    let body = r#"{"model":"m","stream":true,"tools":[{"type":"function","function":
        {"name":"get_weather"}}],"messages":[{"role":"user","content":"hi"}]}"#;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a free port");
    let port = listener.local_addr().expect("a local addr").port();
    let server = tokio::spawn(infr_server::serve_listener(
        Arc::new(crate::cmd::serve::thinking_tests::Scripted(backend(CALL))),
        "m".into(),
        listener,
        1,
        Arc::new(Config::default()),
    ));
    let (status, out) = http_post(port, "/v1/chat/completions", body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let deltas: Vec<serde_json::Value> = out
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str::<serde_json::Value>(d).expect("JSON"))
        .map(|v| v["choices"][0]["delta"].clone())
        .collect();
    let text = |key: &str| {
        deltas
            .iter()
            .filter_map(|d| d[key].as_str())
            .collect::<String>()
    };
    assert_eq!(text("reasoning_content"), "need it", "{out}");
    assert_eq!(text("content"), "", "{out}");
    assert!(
        out.contains("\"get_weather\"") && out.contains("tool_calls"),
        "{out}"
    );
    assert!(!out.contains("analysis") && !out.contains("<|"), "{out}");
}

/// The `data` lines of a streamed reply's deltas, joined: `key` of each.
fn streamed(out: &str, key: &str) -> String {
    out.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str::<serde_json::Value>(d).expect("JSON"))
        .filter_map(|v| v["choices"][0]["delta"][key].as_str().map(str::to_owned))
        .collect()
}

fn assert_no_protocol(text: &str) {
    assert!(
        !text.contains("<|") && text.chars().all(|c| Marker::from_char(c).is_none()),
        "{text:?}"
    );
}

/// gpt-oss-20b itself, greedy, on `Vulkan0`: a streamed chat, a tool call and its result, a
/// forced call, a `response_format` and a Messages request.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "runs gpt-oss-20b on a 24 GB Vulkan card: by hand, and the model must be cached"]
async fn gpt_oss_answers_on_a_real_model() {
    let Some(gguf) = cached_model("ggml-org/gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf") else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "Vulkan0"), ("INFR_CTX", "4096")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_model(&gguf, &cfg).await;
    let chat = |body: serde_json::Value| async move {
        let mut body = body;
        body["model"] = "gpt-oss".into();
        body["temperature"] = 0.into();
        if body["max_tokens"].is_null() {
            body["max_tokens"] = 512.into();
        }
        let (status, out) = http_post(port, "/v1/chat/completions", &body.to_string()).await;
        assert_eq!(status, 200, "{out}");
        out
    };
    let whole = |out: String| -> serde_json::Value {
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        v["choices"][0]["message"].clone()
    };

    let out = chat(serde_json::json!({
        "stream": true,
        "messages": [{"role": "user", "content": "What is 17 * 3? Answer with the number."}],
    }))
    .await;
    let (reasoning, content) = (
        streamed(&out, "reasoning_content"),
        streamed(&out, "content"),
    );
    println!("streamed: reasoning {reasoning:?}, content {content:?}");
    assert!(!reasoning.is_empty());
    assert!(content.contains("51"), "{content:?}");
    assert_no_protocol(&reasoning);
    assert_no_protocol(&content);

    let tools = weather_tools();
    let mut messages = vec![serde_json::json!(
        {"role": "user", "content": "What is the weather in Oslo? Use the tool."}
    )];
    for choice in ["auto", "required"] {
        let turn = whole(
            chat(serde_json::json!({"messages": messages, "tools": tools, "tool_choice": choice}))
                .await,
        );
        println!("{choice}: {turn}");
        let call = &turn["tool_calls"][0]["function"];
        assert_eq!(call["name"], "get_weather", "{turn}");
        assert!(
            call["arguments"]
                .as_str()
                .expect("arguments")
                .contains("Oslo")
        );
    }
    let turn = whole(chat(serde_json::json!({"messages": messages, "tools": tools})).await);
    let id = turn["tool_calls"][0]["id"].clone();
    messages.push(turn);
    messages.push(serde_json::json!({"role": "tool", "tool_call_id": id, "content": "-7 C, snow"}));
    let turn = whole(chat(serde_json::json!({"messages": messages, "tools": tools})).await);
    println!("after the result: {turn}");
    let content = turn["content"].as_str().expect("content");
    assert!(content.contains('7'), "{content:?}");
    assert_no_protocol(content);

    let schema = serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"], "additionalProperties": false});
    let format = serde_json::json!({"type": "json_schema", "json_schema": {"schema": schema}});
    let ask = serde_json::json!([{"role": "user", "content": "Name the capital of France."}]);
    for tools in [serde_json::Value::Null, tools.clone()] {
        let turn = whole(
            chat(serde_json::json!({"messages": ask, "tools": tools, "response_format": format}))
                .await,
        );
        println!("response_format: {turn}");
        if let Some(content) = turn["content"].as_str() {
            serde_json::from_str::<serde_json::Value>(content).expect("JSON content");
        } else {
            assert!(!turn["tool_calls"].is_null(), "{turn}");
        }
    }

    let body = serde_json::json!({
        "model": "gpt-oss",
        "max_tokens": 512,
        "temperature": 0,
        "messages": [{"role": "user", "content": "What is the weather in Oslo? Use the tool."}],
        "tools": [{"name": "get_weather", "input_schema": {"type": "object",
            "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
    });
    let (status, out) = http_post(port, "/v1/messages", &body.to_string()).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    println!("messages: {out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    assert_eq!(v["stop_reason"], "tool_use", "{out}");
    assert_no_protocol(&out);
}

/// A tool that a `tool_reference` loads is defined where the search's result stands, so the
/// prompt before it stays as it was, and can be called only from there on.
#[tokio::test(flavor = "multi_thread")]
async fn a_deferred_tool_is_callable_once_a_search_has_referenced_it() {
    let turns = tool_search_turns();
    let mut histories = Vec::new();
    let mut whole = Vec::new();
    for request in &turns {
        let (status, reply, prompt) = answered(backend(ANSWER), request).await;
        assert_eq!(status, 200, "{reply}");
        // Without the opening of the reply to come.
        let (history, _) = prompt
            .rsplit_once("<|start|>assistant")
            .expect("an opening");
        histories.push(history.to_owned());
        whole.push(prompt);
    }
    for (history, next) in histories.iter().zip(&whole[1..]) {
        assert!(next.starts_with(history.as_str()), "{whole:?}");
    }

    // The definition, as the template writes a result: a JSON string.
    let definition = r#"<function>{\"description\":\"A tool.\",\"name\":\"open\""#;
    assert!(!whole[0].contains("open\\\""), "{}", whole[0]);
    assert_eq!(whole[3].matches(definition).count(), 1, "{}", whole[3]);
    let (listed, _) = whole[3].split_once("<|start|>user").expect("a turn");
    assert!(listed.contains("type find"), "{listed}");
    assert!(!listed.contains("type open"), "{listed}");

    const CALL: &[&str] = &[
        CHANNEL,
        "commentary to=open ",
        CONSTRAIN,
        "json",
        MESSAGE,
        "{\"id\": \"3\"}",
    ];
    // Declared, deferred and not yet referenced.
    let mut unfound = turns[0].clone();
    unfound["tools"] = turns[1]["tools"].clone();
    let (status, reply, _) = answered(backend(CALL), &unfound).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["content"][0]["type"], "thinking", "{reply}");
    assert_eq!(reply["stop_reason"], "end_turn", "{reply}");

    let (status, reply, _) = answered(backend(CALL), &turns[1]).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["content"][0]["type"], "tool_use", "{reply}");
    assert_eq!(reply["content"][0]["name"], "open", "{reply}");
    assert_eq!(reply["content"][0]["input"]["id"], "3", "{reply}");
}
