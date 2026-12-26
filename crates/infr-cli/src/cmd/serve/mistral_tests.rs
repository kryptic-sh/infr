//! Serving a model that marks its calls and reasoning with Mistral's control tokens.

use super::*;
use infr_chat::Marker;

/// A template in Ministral's shape.
const TEMPLATE: &str = "{% for m in messages %}{{ '[INST]' + m.content + '[/INST]' }}{% endfor %}\
                        {# '[TOOL_CALLS]' + name + '[ARGS]' + arguments #}";

/// A backend of a Mistral-format model, replying `reply`.
fn backend(reply: &[&'static str]) -> ScriptBackend {
    let gguf = chat_gguf_with_tokens(TEMPLATE, &["[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]"]);
    ScriptBackend::over(gguf, true, reply)
}

/// A call as the stream decodes it: the markers as their characters.
const CALL: [&str; 4] = [
    "\u{FDD0}",
    "get_weather",
    "\u{FDD1}",
    "{\"city\": \"Oslo\"}",
];

fn run(
    be: &ScriptBackend,
    choice: Option<infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> (Vec<infr_chat::Delta>, infr_server::Finish) {
    let mut deltas = Vec::new();
    let outcome = super::super::reply::run_chat(
        be,
        &user_hi(),
        Some(&weather_tools()),
        choice.as_ref(),
        params,
        &Default::default(),
        &mut |d| deltas.push(d),
    )
    .expect("a reply");
    (deltas, outcome.finish)
}

fn assert_one_call(deltas: &[infr_chat::Delta]) {
    match deltas {
        [infr_chat::Delta::ToolCall { name, arguments }] => {
            assert_eq!(name, "get_weather");
            assert_eq!(arguments, r#"{"city":"Oslo"}"#);
        }
        other => panic!("expected one call: {other:?}"),
    }
}

#[test]
fn a_marked_call_is_a_call() {
    let be = backend(&CALL);
    let (deltas, _) = run(&be, None, &params_with(None));
    assert_one_call(&deltas);
}

/// A forced call primes the model's own marker, not `<tool_call>`.
#[test]
fn a_forced_call_is_primed_with_the_call_marker() {
    let be = backend(&CALL[1..]);
    let (deltas, finish) = run(
        &be,
        Some(infr_chat::ToolChoice::Required),
        &params_with(None),
    );
    assert_one_call(&deltas);
    assert_eq!(finish, infr_server::Finish::ToolCalls);
    let prompts = be.prompts.lock().unwrap();
    assert_eq!(prompts.as_slice(), ["[INST]hi[/INST][TOOL_CALLS]"]);
}

#[test]
fn a_json_reply_may_be_marked_calls() {
    let format = infr_server::ResponseFormat::JsonObject;
    let be = backend(&CALL);
    let (deltas, finish) = run(&be, None, &params_with(Some(format)));
    assert_one_call(&deltas);
    assert_eq!(finish, infr_server::Finish::ToolCalls);
}

/// A completion is raw text: the markers, control tokens, stay out of it.
#[test]
fn a_completion_shows_no_marker() {
    let be = backend(&CALL);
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
    assert_eq!(text, "get_weather{\"city\": \"Oslo\"}");
}

/// The real model calls a tool through the server: Ministral 3 3B on CPU, greedy. Ignored until
/// the `mistral3` architecture loads.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the mistral3 architecture and the Ministral 3 3B GGUF"]
async fn a_tool_call_round_trips_on_a_real_model() {
    let Some(gguf) = cached_model(
        "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
    ) else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "2048")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let mut messages = vec![serde_json::json!(
        {"role": "user", "content": "What is the weather in Oslo? Use the tool."}
    )];
    let ask = |messages: &[serde_json::Value], choice: &str| {
        serde_json::json!({
            "model": "ministral",
            "messages": messages,
            "tools": weather_tools(),
            "tool_choice": choice,
            "temperature": 0,
            "max_tokens": 128,
        })
        .to_string()
    };
    for choice in ["auto", "required"] {
        let (status, out) = http_post(port, "/v1/chat/completions", &ask(&messages, choice)).await;
        assert_eq!(status, 200, "{out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let call = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "get_weather", "{out}");
    }
    let (_, out) = http_post(port, "/v1/chat/completions", &ask(&messages, "auto")).await;
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    let turn = v["choices"][0]["message"].clone();
    let id = turn["tool_calls"][0]["id"].clone();
    messages.push(turn);
    messages.push(serde_json::json!(
        {"role": "tool", "tool_call_id": id, "content": "-7 C, snow"}
    ));
    let (status, out) = http_post(port, "/v1/chat/completions", &ask(&messages, "auto")).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .expect("content");
    assert!(content.contains('7'), "{content:?}");
}

/// A `response_format` call cut off by `max_tokens` goes out as content, without its markers.
#[test]
fn a_cut_constrained_call_shows_no_marker() {
    let mut deltas = Vec::new();
    let mut reply = ConstrainedReply::new(
        Some(infr_chat::ToolSchemas::from_tools(&weather_tools())),
        infr_chat::OutputFormat::Mistral { call_id: false },
    );
    reply.push("\u{FDD0}get_w", &mut |d| deltas.push(d));
    assert!(!reply.finish(&mut |d| deltas.push(d)));
    assert_eq!(content_of(&deltas), "get_w");
}

/// A stop sequence cannot name a marker: what is left of it applies.
#[test]
fn a_stop_sequence_does_not_stop_on_a_marker() {
    let be = backend(&CALL);
    let params = infr_server::GenParams {
        stop: vec!["\u{FDD0}".into(), "\u{FDD1}".into()],
        ..Default::default()
    };
    let (deltas, _) = run(&be, None, &params);
    assert_one_call(&deltas);
}

/// A model with the marker tokens and another template has its markers dropped, so its
/// `<tool_call>` still fires and stop sequences see the text without them.
#[test]
fn a_tagged_template_on_a_marked_vocabulary_ignores_the_markers() {
    let gguf = chat_gguf_with_tokens(
        "{% for m in messages %}{{ m.content }}{% endfor %}",
        &["[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"],
    );
    let reply = [
        "\u{FDD3}",
        "hm",
        "\u{FDD4}",
        "<tool_call>",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}",
        "</tool_call>",
    ];
    let be = ScriptBackend::over(gguf, true, &reply);
    let (deltas, _) = run(&be, None, &params_with(None));
    let calls = deltas
        .iter()
        .filter(|d| matches!(d, infr_chat::Delta::ToolCall { .. }))
        .count();
    assert_eq!(
        (calls, content_of(&deltas).as_str()),
        (1, "hm"),
        "{deltas:?}"
    );
    // A marker's token completes bytes the reader is not given: it counts where it stood, and
    // the tokens after it where they are.
    let reply = ["<think>", "\u{FDD0}", "a", "</think>", "b"];
    let gguf = chat_gguf_with_tokens(
        "{% for m in messages %}{{ m.content }}{% endfor %}",
        &["[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]"],
    );
    let marked = ScriptBackend::over(gguf, true, &reply);
    let outcome = turn(&marked, Some(&weather_tools()), None, &params_with(None)).0;
    assert_eq!(outcome.reasoning_tokens, 2, "a marker left out");

    let params = infr_server::GenParams {
        stop: vec!["hm<tool".into()],
        ..Default::default()
    };
    let (deltas, _) = run(&be, None, &params);
    assert_eq!(content_of(&deltas), "", "{deltas:?}");
}

/// Reasoning marked by Mistral's tokens is counted.
#[test]
fn a_mistral_reply_counts_its_reasoning_tokens() {
    let be = backend(&["\u{FDD3}", "a", "b", "\u{FDD4}", "c"]);
    assert_eq!(
        turn(&be, None, None, &params_with(None)).0.reasoning_tokens,
        2
    );
}
