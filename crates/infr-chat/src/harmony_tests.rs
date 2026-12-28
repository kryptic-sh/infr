use serde_json::json;

use super::*;

const TEMPLATE: &str = "<|start|><|channel|><|message|>";

fn adapted(messages: serde_json::Value) -> serde_json::Value {
    let serde_json::Value::Array(mut messages) = messages else {
        panic!("an array")
    };
    adapt_messages(TEMPLATE, &mut messages);
    messages.into()
}

fn call(id: &str) -> serde_json::Value {
    json!({"id": id, "type": "function", "function": {"name": id, "arguments": {}}})
}

/// As llama.cpp: `thinking` is copied from `reasoning_content`, and a message with calls loses
/// its `content`.
#[test]
fn reasoning_becomes_thinking() {
    let got = adapted(json!([
        {"role": "assistant", "content": "c", "reasoning_content": "r"},
        {"role": "assistant", "content": "c", "reasoning_content": "r", "tool_calls": [call("a")]},
        {"role": "assistant", "content": "c", "tool_calls": [call("a")]},
    ]));
    assert_eq!(got[0]["thinking"], "r");
    assert_eq!(got[0]["content"], "c");
    assert_eq!(got[1]["thinking"], "r");
    assert_eq!(got[1].get("content"), None);
    assert_eq!(got[2]["content"], "c");
    assert_eq!(got[2].get("thinking"), None);
}

#[test]
fn another_template_is_left_alone() {
    let mut messages = vec![json!({"role": "assistant", "reasoning_content": "r"})];
    let before = messages.clone();
    adapt_messages("<|im_start|>", &mut messages);
    assert_eq!(messages, before);
}

/// The template renders a message's first call alone.
#[test]
fn several_calls_become_one_message_each_with_its_result() {
    let got = adapted(json!([
        {"role": "assistant", "content": "c", "tool_calls": [call("a"), call("b"), call("c")]},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "tool", "content": "C"},
        {"role": "user", "content": "u"},
    ]));
    let names: Vec<_> = got
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            m["tool_calls"][0]["function"]["name"]
                .as_str()
                .or_else(|| m["content"].as_str())
                .unwrap()
                .to_owned()
        })
        .collect();
    assert_eq!(names, ["a", "A", "b", "B", "c", "C", "u"]);
    assert_eq!(got[0]["content"], "c");
    assert_eq!(got[2]["content"], "");
}

/// A call whose result is missing takes no other call's, and a result no call asked for is kept.
#[test]
fn a_result_goes_to_the_call_it_names() {
    const TEMPLATE: &str = include_str!("../tests/fixtures/gpt_oss_chat_template.jinja");
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": id}});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": id});
    let shares = |results: Vec<serde_json::Value>| {
        let mut messages =
            vec![json!({"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]})];
        messages.extend(results);
        adapt_messages(TEMPLATE, &mut messages);
        messages
            .iter()
            .map(|m| {
                m["tool_calls"][0]["id"].as_str().map_or_else(
                    || format!("={}", m["content"].as_str().expect("text")),
                    str::to_owned,
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(shares(vec![result("b")]), ["a", "b", "=b"]);
    assert_eq!(
        shares(vec![result("b"), result("z"), result("a"), result("y")]),
        ["a", "=a", "b", "=b", "=z", "=y"]
    );
    assert_eq!(
        shares(vec![result("x"), result("y")]),
        ["a", "=x", "b", "=y"]
    );
}

#[test]
fn a_template_that_renders_every_call_keeps_them_in_one_message() {
    let template = "{# <|start|> <|channel|> <|message|> #}\
        {% for m in messages %}{% for c in m.tool_calls %}{{ c.function.name }} {% endfor %}{% endfor %}";
    let mut messages = vec![json!({"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "function": {"name": "a"}}, {"id": "b", "function": {"name": "b"}}]})];
    let before = messages.clone();
    adapt_messages(template, &mut messages);
    assert_eq!(messages, before);
}

/// A probe that the template refuses says nothing, and an unsplit history loses calls.
#[test]
fn a_template_the_probe_cannot_render_gets_one_message_a_call() {
    let template = "{# <|start|> <|channel|> <|message|> #}{{ raise_exception('no') }}";
    let call = |id: &str| json!({"id": id, "function": {"name": id}});
    let mut messages =
        vec![json!({"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]})];
    adapt_messages(template, &mut messages);
    assert_eq!(messages.len(), 2);
}

#[test]
fn llm_jp_s_dialect_is_not_harmony() {
    let markers = "<|start|> <|channel|> <|message|>";
    assert!(template_is_harmony(markers));
    assert!(!template_is_harmony(&format!(
        "{{#- chat_format=llm-jp-harmony-v1 -#}} {markers}"
    )));
}

/// gpt-oss's prompts, each the one llama.cpp writes for the same messages: see
/// `tests/fixtures/gpt_oss_prompts.py`, which wrote them.
#[test]
fn prompts_are_llama_cpps() {
    const TEMPLATE: &str = include_str!("../tests/fixtures/gpt_oss_chat_template.jinja");
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("../tests/fixtures/gpt_oss_prompts.json")).expect("JSON");
    assert!(!cases.is_empty());
    // Noon UTC on the fixtures' date: that date in every time zone they are read in.
    let now = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_767_355_200);
    for case in cases {
        let messages = case["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .map(as_engine_message)
            .collect();
        let effort = case["effort"].as_str();
        let got = crate::template::render_template_vars(
            TEMPLATE,
            messages,
            case["tools"].clone(),
            "<|startoftext|>",
            "<|return|>",
            true,
            crate::ThinkingVars {
                enable_thinking: true,
                reasoning_effort: effort.map(|e| {
                    crate::Effort::ALL
                        .into_iter()
                        .find(|level| level.as_str() == e)
                        .expect("a level")
                        .as_str()
                }),
            },
            Some(now),
        )
        .expect("renders");
        assert_eq!(
            got,
            case["prompt"].as_str().expect("a prompt"),
            "{}",
            case["name"]
        );
    }
}

/// A fixture's OpenAI message as the renderer hands it to a template: a call's arguments as an
/// object.
fn as_engine_message(message: &serde_json::Value) -> serde_json::Value {
    let mut message = message.clone();
    let calls = message
        .get_mut("tool_calls")
        .and_then(serde_json::Value::as_array_mut);
    for call in calls.into_iter().flatten() {
        let arguments = &mut call["function"]["arguments"];
        *arguments = serde_json::from_str(arguments.as_str().expect("a string")).expect("JSON");
    }
    message
}
