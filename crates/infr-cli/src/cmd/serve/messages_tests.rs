//! `/v1/messages` over the serve backends' own preparation, which the server's tests stub.

use std::sync::Arc;

use infr_chat::{Effort, Thinking};
use infr_server::{GenParams, ThinkingAsk};

use super::prepare::{prepare, render_without_what_fails};
use super::tests::{
    ScriptBackend, cached_qwen3_0_6b, http_post, serve_on_cpu, user_hi, weather_tools,
};
use super::thinking_tests::{Scripted, unreasoning_backend};
use super::*;
use crate::tests::resolve_cfg;

/// Takes `low` and `medium` alone.
const SOME_LEVELS: &str = "{% if reasoning_effort is defined and reasoning_effort not in \
    ['low', 'medium'] %}{{ raise_exception('no') }}{% endif %}\
    {% if enable_thinking is defined and enable_thinking is false %}quiet{% endif %}\
    {{ messages[0].content }}";

/// The answer of a server over `be` to `body` on `path`: the status and the JSON body.
pub(super) async fn post(be: ScriptBackend, path: &str, body: &str) -> (u16, serde_json::Value) {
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

/// Qwen3.5's template, which takes a system message only at the start.
pub(super) const SYSTEM_FIRST: &str =
    include_str!("../../../../infr-chat/tests/fixtures/qwen35_chat_template.jinja");

/// Qwen3's template, which takes one anywhere.
const SYSTEM_ANYWHERE: &str =
    include_str!("../../../../infr-chat/tests/fixtures/qwen3_chat_template.jinja");

/// A conversation with a system message after its first user turn.
const LATER_SYSTEM: &str = r#""messages":[{"role":"user","content":"hi"},
    {"role":"system","content":"a note"}]"#;

pub(super) fn chat_message(role: &str, content: &str) -> infr_chat::ChatMessage {
    infr_chat::ChatMessage {
        role: role.into(),
        content: content.into(),
        ..Default::default()
    }
}

fn ask_for(thinking: Thinking, field: &'static str) -> Option<ThinkingAsk> {
    Some(ThinkingAsk { thinking, field })
}

/// `be` as a server with `sampling.think` off holds it, so that reasoning left on shows.
fn not_reasoning_by_itself(mut be: ScriptBackend) -> ScriptBackend {
    let cfg = resolve_cfg(&[("INFR_THINK", "0")], PartialConfig::default(), &[]);
    be.renderer =
        infr_llama::chat::OaiRenderer::open(be.gguf.path(), Arc::new(cfg)).expect("renderer");
    be
}

fn messages_params() -> GenParams {
    GenParams {
        messages_api: true,
        ..Default::default()
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_system_message_is_answered_on_both_routes() {
    let be = || ScriptBackend::with_template(SYSTEM_FIRST, true, &["ok"]);
    let body = format!(r#"{{"model":"m","max_tokens":4,{LATER_SYSTEM}}}"#);
    let (status, reply) = post(be(), "/v1/messages", &body).await;
    assert_eq!(status, 200, "{reply}");
    let (status, count) = post(be(), "/v1/messages/count_tokens", &body).await;
    assert_eq!(status, 200, "{count}");
    assert!(count["input_tokens"].as_u64() > Some(0), "{count}");
    let body = format!(r#"{{"model":"m",{LATER_SYSTEM}}}"#);
    let (status, reply) = post(be(), "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{reply}");
}

/// A free reply, a forced call and a response format each render the history themselves.
#[test]
fn every_render_of_a_request_folds_a_later_system_message() {
    let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &["ok"]);
    let folded = "<|im_start|>user\nhi\n\n<system>\na note\n</system><|im_end|>\n";
    let tools = weather_tools();
    let format = infr_server::ResponseFormat::JsonSchema(serde_json::json!({"type": "object"}));
    let required = infr_chat::ToolChoice::Required;
    for (messages_api, role) in [(true, "system"), (false, "system"), (false, "developer")] {
        let messages = [chat_message("user", "hi"), chat_message(role, "a note")];
        for (tool_choice, response_format) in [
            (None, None),
            (Some(&required), None),
            (None, Some(format.clone())),
        ] {
            let params = GenParams {
                response_format,
                messages_api,
                ..Default::default()
            };
            let prepared = prepare(&be, &messages, Some(&tools), tool_choice, &params)
                .unwrap_or_else(|e| panic!("{messages_api} {role} {tool_choice:?}: {e}"));
            assert!(prepared.prompt.contains(folded), "{}", prepared.prompt);
        }
    }
}

#[test]
fn a_template_that_takes_a_later_system_message_gets_it_where_it_stands() {
    let be = ScriptBackend::with_template(SYSTEM_ANYWHERE, true, &["ok"]);
    let messages = [chat_message("user", "hi"), chat_message("system", "a note")];
    let in_place = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>system\na note<|im_end|>\n";
    for params in [messages_params(), GenParams::default()] {
        let prepared = prepare(&be, &messages, None, None, &params).expect("prepared");
        assert!(prepared.prompt.starts_with(in_place), "{}", prepared.prompt);
        let as_sent = be.renderer.render(&messages, None).expect("renders");
        assert_eq!(prepared.prompt, as_sent, "{}", params.messages_api);
    }
}

/// Each way a model cannot follow what is asked of its reasoning: the field is left out on the
/// Messages API, and refused on the chat route.
#[test]
fn reasoning_the_model_cannot_give_is_left_out_of_a_messages_request() {
    let ask = |thinking, field| Some(ThinkingAsk { thinking, field });
    let high = Thinking::On {
        effort: Some(Effort::High),
    };
    let effort = ask(high, "output_config.effort");
    // Reads the level and shows no way to be told not to reason.
    let no_switch = "{{ messages[0].content }}[{{ reasoning_effort | default('medium') }}]<think>";
    let tools = weather_tools();
    // Refuses a level only with tools, which the probe does not see.
    let with_tools = "{% if tools and reasoning_effort is defined %}\
        {{ raise_exception('no') }}{% endif %}{{ messages[0].content }}\
        {% if reasoning_effort is defined %}[{{ reasoning_effort }}]{% endif %}<think>";
    for (name, be, tools, asked, prompt) in [
        ("no reasoning", unreasoning_backend(), None, effort, "hi"),
        (
            "a refused level",
            ScriptBackend::with_template(SOME_LEVELS, true, &["ok"]),
            None,
            effort,
            "hi",
        ),
        (
            "no switch",
            ScriptBackend::with_template(no_switch, true, &["ok"]),
            None,
            ask(Thinking::Off, "thinking"),
            "hi[medium]<think>",
        ),
        (
            "a level refused with tools",
            ScriptBackend::with_template(with_tools, true, &["ok"]),
            Some(&tools),
            effort,
            "hi<think>",
        ),
    ] {
        // Against a server that does not reason by itself, so that reasoning left on shows.
        let be = not_reasoning_by_itself(be);
        let params = GenParams {
            thinking: asked,
            ..messages_params()
        };
        let prepared = prepare(&be, &user_hi(), tools, None, &params)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(prepared.prompt, prompt, "{name}");
        let left_out: Vec<&str> = asked.map(|a| a.field).into_iter().collect();
        assert_eq!(prepared.ignored_fields, left_out, "{name}");

        let params = GenParams {
            messages_api: false,
            ..params
        };
        let Err(refused) = prepare(&be, &user_hi(), tools, None, &params) else {
            panic!("{name}: the chat route refuses it");
        };
        let refused = refused.downcast_ref::<infr_server::ParamError>();
        assert_eq!(refused.map(|e| e.param), asked.map(|a| a.field), "{name}");
    }
}

/// A template that fails on what was asked, whether it raises or not: the same messages render
/// without it, on the Messages API.
#[test]
fn a_render_that_fails_on_what_was_asked_is_done_without_it_on_a_messages_request() {
    let effort = ask_for(
        Thinking::On {
            effort: Some(Effort::High),
        },
        "output_config.effort",
    );
    let off = ask_for(Thinking::Off, "thinking");
    // Fails on a level, with no `raise_exception`, and only on some.
    let fails_on_a_level = "{% if reasoning_effort is defined %}{{ {'low': 1}[reasoning_effort] + 1 }}\
        {% endif %}{{ messages[0].content }}<think>";
    let refuses_off = "{% if enable_thinking is false %}{{ raise_exception('always reasons') }}\
        {% endif %}{{ messages[0].content }}<think>";
    let refuses_off_with_tools = "{% if tools and enable_thinking is false %}\
        {{ raise_exception('always reasons') }}{% endif %}{{ messages[0].content }}<think>";
    // Fails with reasoning on, which only a request asks of this server.
    let fails_on = "{% if enable_thinking is true %}{{ raise_exception('no') }}{% endif %}\
        {{ messages[0].content }}<think>";
    // Switched off by the effort and not by the flag, and that only fails with tools.
    let refuses_off_by_effort = "{% if reasoning_effort is defined and reasoning_effort == 'none' %}\
        {% if tools %}{{ raise_exception('no') }}{% endif %}quiet{% else %}\
        {{ messages[0].content }}<think>{% endif %}";
    let tools = weather_tools();
    for (name, template, tools, asked, beside, left_out) in [
        (
            "a level it fails on",
            fails_on_a_level,
            None,
            effort,
            true,
            &["output_config.effort"][..],
        ),
        ("off refused", refuses_off, None, off, false, &["thinking"]),
        (
            "off refused with tools",
            refuses_off_with_tools,
            Some(&tools),
            off,
            false,
            &["thinking"],
        ),
        (
            "off by effort refused with tools",
            refuses_off_by_effort,
            Some(&tools),
            off,
            false,
            &["thinking"],
        ),
        (
            "reasoning refused",
            fails_on,
            None,
            effort,
            true,
            &["output_config.effort", "thinking"],
        ),
    ] {
        let be = ScriptBackend::with_template(template, true, &["ok"]);
        // Where reasoning on is what fails, the server itself must not reason; nor where only
        // the variables of off tell its render from the one that asks nothing.
        let be = match name {
            "reasoning refused" | "off by effort refused with tools" => not_reasoning_by_itself(be),
            _ => be,
        };
        let params = GenParams {
            thinking: asked,
            thinking_beside_effort: beside,
            ..messages_params()
        };
        let prepared = prepare(&be, &user_hi(), tools, None, &params)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(prepared.prompt, "hi<think>", "{name}");
        assert_eq!(prepared.ignored_fields, left_out, "{name}");

        let params = GenParams {
            messages_api: false,
            thinking_beside_effort: false,
            ..params
        };
        assert!(
            prepare(&be, &user_hi(), tools, None, &params).is_err(),
            "{name}: the chat route is as it was"
        );
    }
}

/// A render that got no answer says nothing of what was asked, and each one more would take as
/// long while the request holds its permit to prepare.
#[test]
fn a_render_that_got_no_answer_is_the_last_one() {
    let be = ScriptBackend::with_template("{{ raise_exception('no') }}", true, &["ok"]);
    let raised = || be.renderer.render(&user_hi(), None).expect_err("raises");
    let no_answer = || {
        let e = infr_chat::RenderError::no_answer();
        anyhow::Error::new(infr_chat::TemplateError::Render(e))
    };
    let high = Thinking::On {
        effort: Some(Effort::High),
    };
    let on = Thinking::On { effort: None };
    // Which render gets no answer, what was asked, and whether the server reasons by itself.
    for (silent, asked, thinks) in [
        (1, high, false),
        (1, Thinking::Off, true),
        (2, high, false),
        (3, high, false),
    ] {
        let mut renders = 0;
        let render = |_| {
            renders += 1;
            Err(if renders == silent {
                no_answer()
            } else {
                raised()
            })
        };
        let e = render_without_what_fails(render, Some(asked), thinks, || None)
            .expect_err("no render answers");
        assert_eq!(renders, silent, "{silent} {asked:?}");
        let kept = e.downcast_ref::<infr_chat::TemplateError>();
        assert!(kept.is_some_and(|e| e.raised().is_none()), "{e}");
    }
    // A template that fails every render is asked for each prompt once, and not for the one a
    // render that asks nothing would repeat.
    for (asked, thinks, expected) in [
        (high, false, &[Some(high), Some(on), None][..]),
        (high, true, &[Some(high), Some(on)]),
        (on, true, &[Some(on)]),
        (on, false, &[Some(on), None]),
        (Thinking::Off, false, &[Some(Thinking::Off)]),
        (Thinking::Off, true, &[Some(Thinking::Off), None]),
    ] {
        let mut renders = Vec::new();
        let render = |thinking| {
            renders.push(thinking);
            Err(raised())
        };
        render_without_what_fails(render, Some(asked), thinks, || None)
            .expect_err("no render answers");
        assert_eq!(renders, expected, "{asked:?} {thinks}");
    }
}

/// Each field that asks for reasoning is named where the model does not reason at all.
#[test]
fn a_model_that_does_not_reason_is_said_to_leave_out_every_field_that_asks() {
    let on = |effort| Thinking::On { effort };
    for (asked, beside, left_out) in [
        (ask_for(on(None), "thinking"), false, &["thinking"][..]),
        (
            ask_for(on(Some(Effort::Low)), "output_config.effort"),
            false,
            &["output_config.effort"],
        ),
        (
            ask_for(on(Some(Effort::Low)), "output_config.effort"),
            true,
            &["output_config.effort", "thinking"],
        ),
        (ask_for(Thinking::Off, "thinking"), false, &[]),
    ] {
        let params = GenParams {
            thinking: asked,
            thinking_beside_effort: beside,
            ..messages_params()
        };
        let prepared =
            prepare(&unreasoning_backend(), &user_hi(), None, None, &params).expect("prepared");
        assert_eq!(prepared.ignored_fields, left_out, "{asked:?} {beside}");
    }
}

/// A probe that gets no verdict leaves the messages as sent.
#[test]
fn a_template_whose_probe_is_not_known_gets_the_messages_as_sent() {
    let template = "{% for m in messages %}{% if m.role == 'assistant' %}\
        {{ raise_exception('no replies') }}{% endif %}<{{ m.role }}>{{ m.content }}{% endfor %}";
    assert_eq!(infr_chat::takes_later_system(template), None);
    let be = ScriptBackend::with_template(template, true, &["ok"]);
    let messages = [chat_message("user", "hi"), chat_message("system", "a note")];
    for params in [messages_params(), GenParams::default()] {
        let prepared = prepare(&be, &messages, None, None, &params).expect("prepared");
        assert_eq!(prepared.prompt, "<user>hi<system>a note");
    }
}

/// What a client that sends both with every request meets on a model that does not reason. The
/// server runs on this thread alone, whose log is captured.
#[test]
fn a_model_that_does_not_reason_answers_a_request_that_asks_for_it_and_says_so() {
    let body = r#"{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}],
        "thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}"#;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let log = crate::test_log::logged(|| {
        let (status, reply) = runtime.block_on(post(unreasoning_backend(), "/v1/messages", body));
        assert_eq!(status, 200, "{reply}");
    });
    let said = log
        .lines()
        .filter(|line| line.contains("left out a request's value"))
        .collect::<Vec<_>>();
    let [effort, switch] = said[..] else {
        panic!("a line for each field: {log}");
    };
    assert!(effort.contains("output_config.effort"), "{effort}");
    assert!(switch.contains("\"thinking\""), "{switch}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_malformed_reasoning_field_is_refused_whatever_the_model() {
    for field in [
        r#""thinking":{"type":"sometimes"}"#,
        r#""output_config":{"effort":"none"}"#,
        r#""output_config":{"effort":1}"#,
    ] {
        let body = format!(
            r#"{{"model":"m","max_tokens":4,"messages":[{{"role":"user","content":"hi"}}],{field}}}"#
        );
        let (status, reply) = post(unreasoning_backend(), "/v1/messages", &body).await;
        assert_eq!(status, 400, "{field}: {reply}");
    }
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
pub(super) fn joined(out: &str) -> (serde_json::Value, serde_json::Value, serde_json::Value) {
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

/// A client tool that takes a string `id`.
fn client_tool(name: &str) -> serde_json::Value {
    serde_json::json!({"name": name, "description": "A tool.",
        "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}}})
}

fn deferred(mut tool: serde_json::Value) -> serde_json::Value {
    tool["defer_loading"] = true.into();
    tool
}

/// A conversation that searches for a tool, gets `open`, calls it and finds it again: the
/// request of each of its turns. As Claude Code does it, `open` joins `tools` in the middle once
/// it was found.
pub(super) fn tool_search_turns() -> [serde_json::Value; 4] {
    use serde_json::json;
    let unfound = json!([client_tool("find"), deferred(client_tool("never"))]);
    let found = json!([
        client_tool("find"),
        deferred(client_tool("open")),
        deferred(client_tool("never")),
    ]);
    let mut messages = vec![json!({"role": "user", "content": "Open 3."})];
    let first = json!({"tools": unfound, "messages": messages});
    messages.extend([
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "find", "input": {"id": "open"}},
        ]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a",
            "content": [{"type": "tool_reference", "tool_name": "open"}]}]}),
    ]);
    let second = json!({"tools": found, "messages": messages});
    messages.extend([
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "b", "name": "open", "input": {"id": "3"}},
        ]}),
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "done"},
        ]}),
    ]);
    let third = json!({"tools": found, "messages": messages});
    messages.extend([
        json!({"role": "assistant", "content": [
            {"type": "tool_use", "id": "c", "name": "find", "input": {"id": "open"}},
        ]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c",
            "content": [{"type": "tool_reference", "tool_name": "open"}]}]}),
    ]);
    let fourth = json!({"tools": found, "messages": messages});
    [first, second, third, fourth].map(|mut request| {
        request["model"] = "m".into();
        request["max_tokens"] = 64.into();
        request
    })
}

/// The reply of a server over `be` to the Messages request `request`, and the prompt `be` was
/// given for it.
pub(super) async fn answered(
    be: ScriptBackend,
    request: &serde_json::Value,
) -> (u16, serde_json::Value, String) {
    let prompts = be.prompts.clone();
    let (status, reply) = post(be, "/v1/messages", &request.to_string()).await;
    let prompt = prompts.lock().unwrap().pop().unwrap_or_default();
    (status, reply, prompt)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_search_leaves_the_prompt_before_it_as_it_was() {
    for (name, template) in [("Qwen3.5", SYSTEM_FIRST), ("Qwen3", SYSTEM_ANYWHERE)] {
        let mut histories = Vec::new();
        let mut whole = Vec::new();
        for request in tool_search_turns() {
            let be = ScriptBackend::with_template(template, true, &["ok"]);
            let (status, reply, prompt) = answered(be, &request).await;
            assert_eq!(status, 200, "{name}: {reply}");
            // Without the opening of the reply to come.
            let (history, _) = prompt
                .rsplit_once("<|im_start|>assistant")
                .expect("an opening");
            histories.push(history.to_owned());
            whole.push(prompt);
        }
        assert!(whole[1].starts_with(&histories[0]), "{name}: {whole:?}");
        assert!(whole[2].starts_with(&histories[1]), "{name}: {whole:?}");
        assert!(whole[3].starts_with(&histories[2]), "{name}: {whole:?}");
        // Defined where the search's result stands, and nowhere before it.
        let definition = "<function>{\"description\":\"A tool.\",\"name\":\"open\"";
        assert!(!histories[0].contains("\"open\""), "{name}: {whole:?}");
        assert_eq!(whole[3].matches(definition).count(), 1, "{name}: {whole:?}");
        let again = "[The tool \"open\" is defined above.]";
        assert!(whole[3].contains(again), "{name}: {whole:?}");
        assert!(!whole[3].contains("never"), "{name}: {whole:?}");
    }
}

/// `id` is declared a string, so a reader that knows the schema keeps `3` one.
#[tokio::test(flavor = "multi_thread")]
async fn a_call_of_a_referenced_tool_is_read_by_its_schema() {
    let call = "</think><tool_call>\n<function=open>\n<parameter=id>\n3\n</parameter>\n</function>\n\
                </tool_call>";
    let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &[call]);
    let (status, reply, _) = answered(be, &tool_search_turns()[1]).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["content"][0]["type"], "tool_use", "{reply}");
    assert_eq!(reply["content"][0]["input"]["id"], "3", "{reply}");
}

/// A forced call is primed and constrained, over a prompt that lists what it did.
#[tokio::test(flavor = "multi_thread")]
async fn a_referenced_tool_can_be_forced_without_being_listed() {
    let call = r#"{"name": "open", "arguments": {"id": "3"}}"#;
    let mut request = tool_search_turns()[1].clone();
    request["tool_choice"] = serde_json::json!({"type": "tool", "name": "open"});
    let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &[call]);
    let (status, reply, prompt) = answered(be, &request).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(reply["content"][0]["name"], "open", "{reply}");
    let (listed, _) = prompt.split_once("<|im_start|>user").expect("a turn");
    assert!(listed.contains("\"find\""), "{prompt}");
    assert!(!listed.contains("\"open\""), "{prompt}");
}

/// The grammar of `any` shows in what it refuses: a schema no grammar can hold, in a tool that
/// is offered.
#[tokio::test(flavor = "multi_thread")]
async fn any_offers_a_deferred_tool_only_once_it_is_referenced() {
    let mut unbounded = deferred(client_tool("open"));
    unbounded["input_schema"]["properties"]["id"] =
        serde_json::json!({"type": "integer", "maximum": 1e300});
    let call = r#"{"name": "find", "arguments": {}}"#;
    for (turn, status) in [(0, 200), (1, 400)] {
        let mut request = tool_search_turns()[turn].clone();
        request["tools"] = serde_json::json!([client_tool("find"), unbounded]);
        request["tool_choice"] = serde_json::json!({"type": "any"});
        let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &[call]);
        let (got, reply, _) = answered(be, &request).await;
        assert_eq!(got, status, "{turn}: {reply}");
    }
}
