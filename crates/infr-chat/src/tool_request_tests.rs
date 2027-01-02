use std::sync::atomic::{AtomicU64, Ordering};

use infr_core::config::Config;
use infr_gguf::Gguf;
use tknz::{BpeConfig, BpeModel, TokenKind, Tokenizer, Vocab};

use super::*;
use crate::{ToolCall, render_chat_oai};

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

/// What a GGUF whose chat template is `template` renders of `messages` and `tools`.
fn render(
    template: &str,
    messages: &[ChatMessage],
    tools: Option<&Value>,
) -> Result<String, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // metadata entries
    push_str(&mut b, "tokenizer.chat_template");
    b.extend_from_slice(&8u32.to_le_bytes()); // a string
    push_str(&mut b, template);
    let file = infr_testkit::gguf::TempGguf::write_copy(
        &std::env::temp_dir(),
        &format!("tool-request-{}", SEQ.fetch_add(1, Ordering::Relaxed)),
        &b,
    );
    let gguf = Gguf::open(file.path()).expect("open the GGUF");

    let mut vocab = Vocab::builder();
    vocab.add_token("hi", TokenKind::Normal, None).unwrap();
    let model = BpeModel::without_merges(vocab.build().unwrap(), BpeConfig::default()).unwrap();
    let tokenizer = Tokenizer::builder(model).build().unwrap();
    render_chat_oai(
        &gguf,
        &tokenizer,
        None,
        messages,
        tools,
        true,
        &Config::default(),
    )
    .map_err(|e| match e.raised() {
        Some(raised) => format!("raised: {raised}"),
        None => e.to_string(),
    })
}

/// A call whose `arguments` string did not decode, as a request's parser hands it on.
fn call_with_text(text: &str) -> Vec<ChatMessage> {
    let mut messages = call_with(text.into());
    messages[0].tool_calls.as_mut().expect("a call")[0].arguments_not_json = true;
    messages
}

fn call_with(arguments: Value) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "assistant".into(),
        tool_calls: Some(vec![ToolCall {
            name: "weather".into(),
            arguments,
            id: None,
            arguments_not_json: false,
        }]),
        ..ChatMessage::default()
    }]
}

/// The order and filling of `common_chat_tools_to_json_oaicompat` (llama.cpp, common/chat.cpp).
#[test]
fn the_tool_block_is_rebuilt_as_llama_server_rebuilds_it() {
    let tools = json!([
        {"function": {"parameters": {"type": "object"}, "strict": true, "name": "a"},
         "type": "function", "extra": 1},
        {"type": "function", "defer_loading": true,
         "function": {"name": "b", "description": "does b"}},
    ]);
    assert_eq!(
        render("{{ tools | tojson }}", &[], Some(&tools)).unwrap(),
        concat!(
            r#"[{"type": "function", "function": {"name": "a", "description": "", "#,
            r#""parameters": {"type": "object"}}}, "#,
            r#"{"type": "function", "function": {"name": "b", "description": "does b", "#,
            r#""parameters": {}, "defer_loading": true}}]"#,
        )
    );
}

#[test]
fn a_null_description_is_rendered_empty() {
    let tools = json!([{"type": "function", "function": {"name": "a", "description": null}}]);
    assert_eq!(
        render(
            "{{ tools[0].function.description | tojson }}",
            &[],
            Some(&tools)
        )
        .unwrap(),
        r#""""#
    );
}

#[test]
fn an_empty_tool_array_is_no_tools() {
    assert_eq!(
        render("{{ tools is none }}", &[], Some(&json!([]))).unwrap(),
        "True"
    );
}

const TAKES_OBJECT: &str = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
    {% for k, v in c.function.arguments | items %}{{ k }}={{ v }}{% endfor %}\
    {% endfor %}{% endfor %}";

const TAKES_TEXT: &str = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
    {% if c.function.arguments is string %}{{ c.function.arguments }}{% endif %}\
    {% endfor %}{% endfor %}";

/// llama.cpp's `func_args_not_string` (common/chat.cpp).
#[test]
fn arguments_that_are_not_json_are_refused_where_the_template_takes_an_object() {
    let refused = render(TAKES_OBJECT, &call_with_text("{city"), None).unwrap_err();
    assert!(
        refused.starts_with("raised: the arguments of the tool call to `weather` are not JSON"),
        "{refused}"
    );
    assert_eq!(
        render(TAKES_OBJECT, &call_with(json!({"city": "Pula"})), None).unwrap(),
        "city=Pula"
    );
}

#[test]
fn a_decoded_string_argument_is_not_taken_for_undecoded_text() {
    let either = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
        {% if c.function.arguments is mapping %}\
        {% for k, v in c.function.arguments | items %}{{ k }}={{ v }}{% endfor %}\
        {% else %}{{ c.function.arguments }}{% endif %}{% endfor %}{% endfor %}";
    assert_eq!(
        render(either, &call_with("hello".into()), None).unwrap(),
        "hello"
    );
}

#[test]
fn arguments_that_are_not_json_reach_a_template_that_takes_text() {
    assert_eq!(
        render(TAKES_TEXT, &call_with_text("{city"), None).unwrap(),
        "{city"
    );
}
