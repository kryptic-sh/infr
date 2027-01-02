use serde_json::{Value, json};

use super::{adapt_messages, hash_id, is_valid_id};
use crate::render_template;

/// Mistral-7B-v0.3 / Mistral-Small-3.1 style template that validates 9-char IDs with
/// `raise_exception` on both `tool_calls[*].id` and `tool_call_id`.
const MISTRAL_JSON_TEMPLATE: &str = "\
{%- for m in messages -%}\
{%- if m.role == 'user' -%}[INST]{{ m.content }}[/INST]\
{%- elif m.role == 'assistant' and m.tool_calls -%}\
[TOOL_CALLS][\
{%- for tc in m.tool_calls -%}\
{%- if tc.id is not defined or tc.id|length != 9 or not tc.id.isalnum() -%}\
{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\
{%- endif -%}\
{\"name\": \"{{ tc.function.name }}\", \"id\": \"{{ tc.id }}\"}\
{%- if not loop.last %}, {% endif -%}\
{%- endfor -%}\
]</s>\
{%- elif m.role == 'assistant' -%}{{ m.content }}</s>\
{%- elif m.role == 'tool' -%}\
{%- if m.tool_call_id is not defined or m.tool_call_id|length != 9 or not m.tool_call_id.isalnum() -%}\
{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\
{%- endif -%}\
[TOOL_RESULTS]{\"call_id\": \"{{ m.tool_call_id }}\", \"content\": {{ m.content | tojson }}}[/TOOL_RESULTS]\
{%- endif -%}\
{%- endfor -%}";

/// Mistral-Small-3.2 style template using `[CALL_ID]` and `[ARGS]`.
const MISTRAL_CALL_ID_TEMPLATE: &str = "\
{%- for m in messages -%}\
{%- if m.role == 'user' -%}[INST]{{ m.content }}[/INST]\
{%- elif m.role == 'assistant' and m.tool_calls -%}\
{%- for tc in m.tool_calls -%}\
{%- if tc.id is not defined or tc.id|length != 9 -%}\
{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\
{%- endif -%}\
[TOOL_CALLS]{{ tc.function.name }}[CALL_ID]{{ tc.id }}[ARGS]{{ tc.function.arguments | tojson }}\
{%- endfor -%}\
{%- elif m.role == 'tool' -%}\
{%- if m.tool_call_id is not defined or m.tool_call_id|length != 9 -%}\
{{ raise_exception('Tool call IDs should be alphanumeric strings with length 9!') }}\
{%- endif -%}\
[TOOL_RESULTS]{\"call_id\": \"{{ m.tool_call_id }}\", \"content\": {{ m.content | tojson }}}[/TOOL_RESULTS]\
{%- endif -%}\
{%- endfor -%}";

/// Ministral-3 style template with `[TOOL_CALLS]` and `[ARGS]` that neither writes `[CALL_ID]`
/// nor checks IDs.
const MINISTRAL_NO_ID_TEMPLATE: &str = "\
{%- for m in messages -%}\
{%- if m.role == 'user' -%}[INST]{{ m.content }}[/INST]\
{%- elif m.role == 'assistant' and m.tool_calls -%}\
{%- for tc in m.tool_calls -%}\
[TOOL_CALLS]{{ tc.function.name }}[ARGS]{{ tc.function.arguments | tojson }}\
{%- endfor -%}\
{%- elif m.role == 'tool' -%}\
[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]\
{%- endif -%}\
{%- endfor -%}";

fn conversation(ids: &[&str]) -> Vec<Value> {
    let calls: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            json!({
                "id": id,
                "type": "function",
                "function": {"name": format!("tool_{i}"), "arguments": {"n": i}},
            })
        })
        .collect();
    let mut msgs = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "", "tool_calls": calls}),
    ];
    for id in ids {
        msgs.push(json!({
            "role": "tool",
            "tool_call_id": id,
            "name": "tool",
            "content": "ok",
        }));
    }
    msgs
}

#[test]
fn client_minted_ids_normalize_deterministically_and_pair_in_mistral_templates() {
    let raw_ids = ["call_abc123456789", "toolu_01XyZ"];
    let expected_0 = hash_id(raw_ids[0], 0);
    let expected_1 = hash_id(raw_ids[1], 0);
    assert!(is_valid_id(&expected_0));
    assert!(is_valid_id(&expected_1));
    assert_ne!(expected_0, expected_1);

    for template in [MISTRAL_JSON_TEMPLATE, MISTRAL_CALL_ID_TEMPLATE] {
        let out = render_template(
            template,
            conversation(&raw_ids),
            Value::Null,
            "",
            "",
            false,
            true,
        )
        .expect("Mistral template should render with normalized IDs");

        assert!(
            !out.contains("call_abc123456789") && !out.contains("toolu_01XyZ"),
            "raw client IDs leaked into prompt: {out}"
        );
        assert!(out.contains(&expected_0), "{out}");
        assert!(out.contains(&expected_1), "{out}");

        // Same IDs appear in both the assistant tool_calls block and the tool result block.
        assert_eq!(out.matches(&expected_0).count(), 2, "{out}");
        assert_eq!(out.matches(&expected_1).count(), 2, "{out}");

        // Re-rendering in a later turn maps the same raw IDs identically.
        let mut later = conversation(&raw_ids);
        later.push(json!({"role": "user", "content": "next"}));
        let out_later = render_template(template, later, Value::Null, "", "", false, true).unwrap();
        assert!(out_later.starts_with(&out), "{out_later}");
    }
}

#[test]
fn valid_nine_char_alphanumeric_ids_pass_through_unchanged() {
    let valid_ids = ["a1B2c3D4e", "012345678"];
    for template in [MISTRAL_JSON_TEMPLATE, MISTRAL_CALL_ID_TEMPLATE] {
        let out = render_template(
            template,
            conversation(&valid_ids),
            Value::Null,
            "",
            "",
            false,
            true,
        )
        .unwrap();
        assert_eq!(out.matches("a1B2c3D4e").count(), 2, "{out}");
        assert_eq!(out.matches("012345678").count(), 2, "{out}");
    }

    // Mixing a valid 9-char ID and a client-minted ID preserves the valid one untouched.
    let mixed = ["a1B2c3D4e", "call_abc123456789"];
    let out = render_template(
        MISTRAL_JSON_TEMPLATE,
        conversation(&mixed),
        Value::Null,
        "",
        "",
        false,
        true,
    )
    .unwrap();
    let expected = hash_id("call_abc123456789", 0);
    assert_eq!(out.matches("a1B2c3D4e").count(), 2, "{out}");
    assert_eq!(out.matches(&expected).count(), 2, "{out}");
}

#[test]
fn non_mistral_templates_keep_client_minted_ids_unchanged() {
    const GENERIC: &str = "\
{% for m in messages %}\
{% for tc in m.tool_calls or [] %}call:{{ tc.id }} {% endfor %}\
{% if m.tool_call_id %}res:{{ m.tool_call_id }} {% endif %}\
{% endfor %}";

    let raw_ids = ["call_abc123456789", "toolu_01XyZ"];
    let out = render_template(
        GENERIC,
        conversation(&raw_ids),
        Value::Null,
        "",
        "",
        false,
        true,
    )
    .unwrap();
    assert_eq!(
        out,
        "call:call_abc123456789 call:toolu_01XyZ res:call_abc123456789 res:toolu_01XyZ "
    );

    // Real Qwen3 fixture also keeps IDs untouched (it ignores IDs or keeps any client ID).
    let qwen3 = include_str!("../tests/fixtures/qwen3_chat_template.jinja");
    let mut msgs = conversation(&raw_ids);
    adapt_messages(qwen3, &mut msgs);
    assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_abc123456789");
    assert_eq!(msgs[1]["tool_calls"][1]["id"], "toolu_01XyZ");
    assert_eq!(msgs[2]["tool_call_id"], "call_abc123456789");
    assert_eq!(msgs[3]["tool_call_id"], "toolu_01XyZ");
}

#[test]
fn mistral_template_without_id_requirement_keeps_ids_unchanged() {
    let mut msgs = conversation(&["call_abc123456789"]);
    adapt_messages(MINISTRAL_NO_ID_TEMPLATE, &mut msgs);
    assert_eq!(msgs[1]["tool_calls"][0]["id"], "call_abc123456789");
    assert_eq!(msgs[2]["tool_call_id"], "call_abc123456789");
}

#[test]
fn nine_char_non_alphanumeric_id_is_normalized() {
    let out = render_template(
        MISTRAL_JSON_TEMPLATE,
        conversation(&["call_1234"]),
        Value::Null,
        "",
        "",
        false,
        true,
    )
    .unwrap();
    let expected = hash_id("call_1234", 0);
    assert!(!out.contains("call_1234"), "{out}");
    assert_eq!(out.matches(&expected).count(), 2, "{out}");
}

#[test]
fn collision_with_existing_valid_id_is_avoided_while_preserving_pairing() {
    let raw = "call_abc123456789";
    let colliding_valid = hash_id(raw, 0);
    assert!(is_valid_id(&colliding_valid));
    let next_candidate = hash_id(raw, 1);
    assert_ne!(colliding_valid, next_candidate);

    let mut msgs = conversation(&[&colliding_valid, raw]);
    adapt_messages(MISTRAL_JSON_TEMPLATE, &mut msgs);

    assert_eq!(msgs[1]["tool_calls"][0]["id"], colliding_valid);
    assert_eq!(msgs[2]["tool_call_id"], colliding_valid);
    assert_eq!(msgs[1]["tool_calls"][1]["id"], next_candidate);
    assert_eq!(msgs[3]["tool_call_id"], next_candidate);
}

#[test]
fn chat_message_roundtrip_normalizes_client_ids_for_mistral() {
    let history = [
        crate::ChatMessage {
            role: "user".into(),
            content: "weather?".into(),
            ..Default::default()
        },
        crate::ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![crate::ToolCall {
                name: "get_weather".into(),
                arguments: json!({"city": "Paris"}),
                id: Some("call_abc123456789".into()),
                arguments_not_json: false,
            }]),
            ..Default::default()
        },
        crate::ChatMessage {
            role: "tool".into(),
            content: "sunny".into(),
            tool_call_id: Some("call_abc123456789".into()),
            ..Default::default()
        },
    ];
    let msgs = history
        .iter()
        .map(crate::template::message_to_json)
        .collect();
    let out = render_template(
        MISTRAL_JSON_TEMPLATE,
        msgs,
        Value::Null,
        "",
        "",
        false,
        true,
    )
    .unwrap();
    let expected = hash_id("call_abc123456789", 0);
    assert_eq!(out.matches(&expected).count(), 2, "{out}");
}
