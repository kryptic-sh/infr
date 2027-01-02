//! A system or `developer` message after the conversation's start on `/v1/chat/completions`.

use infr_chat::{Effort, Thinking, ToolCall};
use infr_server::{GenParams, ThinkingAsk};

use super::messages_tests::{SYSTEM_FIRST, chat_message, post};
use super::prepare::prepare;
use super::tests::{ScriptBackend, weather_tools};

/// Renders no system or `developer` message but the first message, and says nothing of the ones
/// it leaves out, as gpt-oss's template does. `<|channel|>` keeps `developer` as it is.
const DROPS_LATER: &str = "{% for m in messages %}\
    {% if loop.first or m.role not in ['system', 'developer'] %}\
    <|channel|>{{ m.role }}:{{ m.content }}\n{% endif %}{% endfor %}";

/// gpt-oss's template, which leaves out a later system message and renders one call of a message.
const GPT_OSS: &str =
    include_str!("../../../../infr-chat/tests/fixtures/gpt_oss_chat_template.jinja");

/// The prompt the chat route generates from for `messages`, a JSON array, on `template`.
async fn chat_prompt(template: &str, messages: &str) -> String {
    let be = ScriptBackend::with_template(template, true, &["ok"]);
    let prompts = be.prompts.clone();
    let body = format!(r#"{{"model":"m","messages":{messages}}}"#);
    let (status, reply) = post(be, "/v1/chat/completions", &body).await;
    assert_eq!(status, 200, "{reply}");
    let prompts = prompts.lock().expect("the prompts");
    prompts.last().expect("a generation").clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_later_system_or_developer_message_is_folded_where_the_template_raises_or_drops_it() {
    for role in ["system", "developer"] {
        let messages =
            format!(r#"[{{"role":"user","content":"hi"}},{{"role":"{role}","content":"a note"}}]"#);
        for (template, folded) in [
            (
                SYSTEM_FIRST,
                "<|im_start|>user\nhi\n\n<system>\na note\n</system><|im_end|>\n",
            ),
            (
                DROPS_LATER,
                "<|channel|>user:hi\n\n<system>\na note\n</system>\n",
            ),
        ] {
            let prompt = chat_prompt(template, &messages).await;
            assert!(prompt.starts_with(folded), "{role}: {prompt}");
        }
    }
}

/// Two at the start made Qwen3.5 raise, and the second of them was dropped by a template as
/// gpt-oss's is. A lone leading one stays as sent.
#[tokio::test(flavor = "multi_thread")]
async fn system_messages_that_open_a_chat_are_joined_where_the_template_takes_no_later_one() {
    let messages = r#"[{"role":"developer","content":"one"},
        {"role":"system","content":"two"},{"role":"user","content":"hi"}]"#;
    let prompt = chat_prompt(SYSTEM_FIRST, messages).await;
    let joined = "<|im_start|>system\none\n\ntwo<|im_end|>\n";
    assert!(prompt.starts_with(joined), "{prompt}");
    let prompt = chat_prompt(DROPS_LATER, messages).await;
    assert_eq!(
        prompt,
        "<|channel|>developer:one\n\ntwo\n<|channel|>user:hi\n"
    );
    let lone = r#"[{"role":"developer","content":"one"},{"role":"user","content":"hi"}]"#;
    let prompt = chat_prompt(DROPS_LATER, lone).await;
    assert_eq!(prompt, "<|channel|>developer:one\n<|channel|>user:hi\n");
}

/// The template's other complaints are still the request's fault, in its own words.
#[tokio::test(flavor = "multi_thread")]
async fn a_leading_system_message_the_template_refuses_is_still_a_400() {
    let no_system = "{% for m in messages %}{% if m.role == 'system' %}\
        {{ raise_exception('System role not supported') }}{% endif %}{{ m.content }}{% endfor %}";
    let body = r#"{"model":"m","messages":[{"role":"system","content":"be brief"},
        {"role":"user","content":"hi"},{"role":"system","content":"a note"}]}"#;
    let be = ScriptBackend::with_template(no_system, true, &["ok"]);
    let (status, reply) = post(be, "/v1/chat/completions", body).await;
    assert_eq!(status, 400, "{reply}");
    assert_eq!(reply["error"]["param"], "messages", "{reply}");
    assert_eq!(
        reply["error"]["message"],
        "the chat template refused the messages: System role not supported"
    );
}

/// The second render, without the level, is of the folded history too.
#[test]
fn a_refused_level_is_named_when_a_later_system_message_is_folded() {
    let template = "{% if tools and reasoning_effort is defined %}\
        {{ raise_exception('no level') }}{% endif %}\
        {% for m in messages %}{% if m.role == 'system' and not loop.first %}\
        {{ raise_exception('System first') }}{% endif %}{{ m.content }}{% endfor %}<think>";
    let be = ScriptBackend::with_template(template, true, &["ok"]);
    let messages = [chat_message("user", "hi"), chat_message("system", "a note")];
    let params = GenParams {
        thinking: Some(ThinkingAsk {
            thinking: Thinking::On {
                effort: Some(Effort::High),
            },
            field: "reasoning_effort",
        }),
        ..Default::default()
    };
    let Err(refused) = prepare(&be, &messages, Some(&weather_tools()), None, &params) else {
        panic!("the level is refused");
    };
    let refused = refused.downcast_ref::<infr_server::ParamError>();
    assert_eq!(refused.map(|e| e.param), Some("reasoning_effort"));
}

/// An assistant turn that reasoned and called a tool.
fn calling(reasoning: &str) -> infr_chat::ChatMessage {
    infr_chat::ChatMessage {
        reasoning_content: Some(reasoning.into()),
        tool_calls: Some(vec![ToolCall {
            name: "get_weather".into(),
            arguments: serde_json::json!({"city": "Pula"}),
            id: Some("call".into()),
            arguments_not_json: false,
        }]),
        ..chat_message("assistant", "")
    }
}

/// A user turn that a system message parts from a tool result: its own turn on the chat route,
/// text of the result's turn on the Messages API.
#[test]
fn a_user_turn_after_a_noted_tool_result_stays_the_users_on_chat_alone() {
    let messages = [
        chat_message("user", "What is the weather?"),
        calling("Look."),
        chat_message("tool", "sun"),
        chat_message("system", "a note"),
        chat_message("user", "And tomorrow?"),
    ];
    let noted = "sun\n\n<system>\na note\n</system>";
    for (template, apart, joined) in [
        (
            SYSTEM_FIRST,
            "\n</tool_response><|im_end|>\n<|im_start|>user\nAnd tomorrow?<|im_end|>\n",
            "\n\nAnd tomorrow?\n</tool_response><|im_end|>\n",
        ),
        (
            DROPS_LATER,
            "\n<|channel|>user:And tomorrow?\n",
            "\n\nAnd tomorrow?\n",
        ),
    ] {
        let be = ScriptBackend::with_template(template, true, &["ok"]);
        for (messages_api, after) in [(false, apart), (true, joined)] {
            let params = GenParams {
                messages_api,
                ..Default::default()
            };
            let prompt = prepare(&be, &messages, None, None, &params)
                .expect("prepared")
                .prompt;
            let expected = format!("{noted}{after}");
            assert!(prompt.contains(&expected), "{messages_api}: {prompt}");
        }
    }
}

/// A template that ignores `tool` messages, as rwkv-world's does: a system message is rendered
/// at the front, `user` and non-empty `assistant` turns in place.
const IGNORES_TOOL_RESULTS: &str = "{% for m in messages %}{% if m.role == 'system' %}\
    System:{{ m.content }}\n{% endif %}{% endfor %}\
    {% for m in messages %}{% if m.role == 'user' %}\
    User:{{ m.content }}\n{% endif %}\
    {% if m.role == 'assistant' and m.content %}\
    Assistant:{{ m.content }}\n{% endif %}{% endfor %}";

/// A later system message is not lost in a tool result the template does not render.
#[test]
fn a_noted_tool_result_keeps_its_note_when_the_template_ignores_tool_results() {
    let be = ScriptBackend::with_template(IGNORES_TOOL_RESULTS, true, &["ok"]);
    let tools = weather_tools();
    let note = "<system>\na note\n</system>";
    let prepared = |messages: &[infr_chat::ChatMessage]| {
        prepare(&be, messages, Some(&tools), None, &GenParams::default())
            .expect("prepared")
            .prompt
    };
    // No turn follows the noted result: the note is a user turn of its own.
    let messages = [
        chat_message("user", "What is the weather?"),
        calling("Look."),
        result("call", "sun"),
        chat_message("system", "a note"),
        result("call", "rain"),
    ];
    let prompt = prepared(&messages);
    assert_eq!(prompt.matches(note).count(), 1, "{prompt}");
    assert!(prompt.contains(&format!("User:{note}")), "{prompt}");
    // A user turn follows: the note goes in front of it.
    let messages = [
        chat_message("user", "What is the weather?"),
        calling("Look."),
        result("call", "sun"),
        chat_message("system", "a note"),
        chat_message("user", "And tomorrow?"),
    ];
    let prompt = prepared(&messages);
    assert_eq!(prompt.matches(note).count(), 1, "{prompt}");
    assert!(
        prompt.contains(&format!("User:{note}\n\nAnd tomorrow?")),
        "{prompt}"
    );
}

/// A template that renders later system messages where they stand, yet like gemma-4's only
/// renders a tool result directly after its call (or after another result of the same call).
const TOOL_RESULT_ONLY_AFTER_CALL: &str = "\
    {% set ns = namespace(ok=false) %}{% for m in messages %}\
    {% if m.role == 'assistant' %}\
    {% if m.tool_calls %}{% set ns.ok = true %}{% else %}{% set ns.ok = false %}{% endif %}\
    {% if m.content %}A:{{ m.content }}\n{% endif %}\
    {% elif m.role == 'tool' %}\
    {% if ns.ok %}T:{{ m.content }}\n{% endif %}\
    {% elif m.role == 'system' %}\
    {% set ns.ok = false %}S:{{ m.content }}\n\
    {% else %}\
    {% set ns.ok = false %}U:{{ m.content }}\n{% endif %}{% endfor %}";

/// A system message between a call and its result is folded into the result, while other later
/// system messages stay where the template renders them.
#[test]
fn a_system_message_between_a_call_and_its_result_keeps_both_and_other_notes_in_place() {
    let be = ScriptBackend::with_template(TOOL_RESULT_ONLY_AFTER_CALL, true, &["ok"]);
    let tools = weather_tools();
    let render = |messages: &[infr_chat::ChatMessage]| {
        prepare(&be, messages, Some(&tools), None, &GenParams::default())
            .expect("prepared")
            .prompt
    };
    let messages = [
        chat_message("user", "What is the weather?"),
        calling("Look."),
        chat_message("system", "between"),
        result("call", "sun"),
        chat_message("user", "And tomorrow?"),
        chat_message("system", "later"),
        chat_message("user", "Tomorrow too?"),
    ];
    let prompt = render(&messages);
    assert!(
        prompt.contains("T:<system>\nbetween\n</system>\n\nsun\n"),
        "{prompt}"
    );
    assert!(prompt.contains("S:later\n"), "{prompt}");
    assert!(!prompt.contains("<system>\nlater\n</system>"), "{prompt}");
    assert_eq!(prompt.matches("<system>").count(), 1, "{prompt}");
    let messages = [
        chat_message("user", "What is the weather?"),
        calling("Look."),
        result("call", "sun"),
        chat_message("system", "between"),
        result("call", "rain"),
    ];
    let prompt = render(&messages);
    assert!(
        prompt.contains("T:sun\n\n<system>\nbetween\n</system>\nT:rain\n"),
        "{prompt}"
    );
}

/// Each turn's prompt starts the next one's, so what a slot holds of it stays good.
#[test]
fn a_prompt_with_a_user_turn_after_a_noted_tool_result_starts_the_next_turn_s() {
    let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &["ok"]);
    let first = vec![
        chat_message("user", "What is the weather?"),
        calling("Look."),
        chat_message("tool", "sun"),
        chat_message("system", "a note"),
        chat_message("user", "And tomorrow?"),
    ];
    let mut second = first.clone();
    second.extend([calling("Again."), chat_message("tool", "rain")]);
    for messages_api in [false, true] {
        let params = GenParams {
            messages_api,
            ..Default::default()
        };
        let [first, second] = [&first, &second].map(|messages| {
            prepare(&be, messages, None, None, &params)
                .expect("prepared")
                .prompt
        });
        assert!(
            second.starts_with(&first),
            "{messages_api}: {first:?} {second:?}"
        );
    }
}

/// Each turn's prompt starts the next one's, so what a slot holds of it stays good.
#[test]
fn a_chat_prompt_starts_the_next_turn_s_with_later_system_messages() {
    let be = ScriptBackend::with_template(SYSTEM_FIRST, true, &["ok"]);
    let tools = weather_tools();
    let first = vec![
        chat_message("system", "lead"),
        chat_message("user", "What is the weather?"),
        chat_message("developer", "note one"),
    ];
    let mut second = first.clone();
    second.extend([
        calling("Look."),
        chat_message("system", "note two"),
        chat_message("tool", "sun"),
    ]);
    let mut third = second.clone();
    third.extend([
        calling("Again."),
        chat_message("tool", "rain"),
        chat_message("system", "note three"),
    ]);
    let prompts = [first, second, third].map(|messages| {
        prepare(&be, &messages, Some(&tools), None, &GenParams::default())
            .expect("prepared")
            .prompt
    });
    for pair in prompts.windows(2) {
        assert!(pair[1].starts_with(&pair[0]), "{pair:?}");
    }
    for note in ["note one", "note two", "note three"] {
        assert!(prompts[2].contains(note), "{note}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn gpt_oss_gets_a_later_system_or_developer_message_and_the_users_turn_apart() {
    for role in ["system", "developer"] {
        let messages = format!(
            r#"[{{"role":"user","content":"Weather?"}},
                {{"role":"assistant","content":"","tool_calls":[{{"id":"a","type":"function",
                    "function":{{"name":"first","arguments":"{{}}"}}}}]}},
                {{"role":"tool","tool_call_id":"a","content":"sun"}},
                {{"role":"{role}","content":"a note"}},
                {{"role":"user","content":"And tomorrow?"}}]"#
        );
        let prompt = chat_prompt(GPT_OSS, &messages).await;
        let expected = "<|message|>\"sun\\n\\n<system>\\na note\\n</system>\"<|end|>\
            <|start|>user<|message|>And tomorrow?<|end|>";
        assert!(prompt.contains(expected), "{role}: {prompt}");
    }
}

/// An assistant turn that calls `first` and then `second`.
fn calling_two() -> infr_chat::ChatMessage {
    let call = |name: &str, id: &str| ToolCall {
        name: name.into(),
        arguments: serde_json::json!({}),
        id: Some(id.into()),
        arguments_not_json: false,
    };
    infr_chat::ChatMessage {
        tool_calls: Some(vec![call("first", "a"), call("second", "b")]),
        ..chat_message("assistant", "")
    }
}

fn result(id: &str, content: &str) -> infr_chat::ChatMessage {
    infr_chat::ChatMessage {
        tool_call_id: Some(id.into()),
        ..chat_message("tool", content)
    }
}

/// The template's render of one call to `name` and of its `result`, which is JSON text.
fn exchange(name: &str, result: &str) -> String {
    format!(
        "<|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>{{}}<|call|>\
         <|start|>functions.{name} to=assistant<|channel|>commentary<|message|>{result}<|end|>"
    )
}

/// The calls of one message are split, one to a message, by the render, after the fold: split
/// before it, a system message between two results would end the collecting of them.
#[test]
fn each_of_two_results_follows_its_call_with_a_system_message_among_them() {
    let be = ScriptBackend::with_template(GPT_OSS, true, &["ok"]);
    let (a, b) = (result("a", "A"), result("b", "B"));
    let note = chat_message("system", "a note");
    let noted = |content| format!("\"{content}\\n\\n<system>\\na note\\n</system>\"");
    let bare = |content| format!("\"{content}\"");
    for (results, first, second) in [
        ([&a, &note, &b], noted("A"), bare("B")),
        ([&a, &b, &note], bare("A"), noted("B")),
        ([&b, &note, &a], bare("A"), noted("B")),
        ([&b, &a, &note], noted("A"), bare("B")),
    ] {
        let mut messages = vec![chat_message("user", "Weather?"), calling_two()];
        messages.extend(results.into_iter().cloned());
        messages.push(chat_message("user", "And tomorrow?"));
        let prompt = |messages: &[infr_chat::ChatMessage]| {
            prepare(&be, messages, None, None, &GenParams::default())
                .expect("prepared")
                .prompt
        };
        let whole = prompt(&messages);
        let expected = format!(
            "{}{}<|start|>user<|message|>And tomorrow?<|end|>",
            exchange("first", &first),
            exchange("second", &second),
        );
        assert!(whole.contains(&expected), "{whole}");
        assert_eq!(whole.matches("a note").count(), 1, "{whole}");

        // The turn that made the calls starts this one, and this one the next.
        let before = prompt(&messages[..1]);
        assert!(whole.starts_with(&before), "{before:?} {whole:?}");
        let mut next = messages.clone();
        next.extend([
            chat_message("assistant", "Sun."),
            chat_message("user", "Thanks."),
        ]);
        let next = prompt(&next);
        assert!(next.starts_with(&whole), "{whole:?} {next:?}");
    }
}
