use super::*;

/// The history renders reasoning as `thinking` blocks only for a template that takes them.
#[test]
fn reasoning_is_replayed_as_thinking_blocks_where_the_template_takes_them() {
    let history = || {
        vec![
            json!({"role": "user", "content": "q", "reasoning_content": "kept"}),
            json!({"role": "assistant", "content": "a", "reasoning_content": "why"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "only"}),
        ]
    };
    let mut got = history();
    replay_thinking_blocks("[THINK] block['type'] == 'thinking'", &mut got);
    assert_eq!(got[0], history()[0]);
    assert_eq!(
        got[1],
        json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "why"},
            {"type": "text", "text": "a"},
        ]})
    );
    assert_eq!(
        got[2],
        json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "only"}]})
    );
    for template in [
        "[TOOL_CALLS] text only",
        "[THINK] without the block type",
        "block['type'] == 'thinking' without the marker",
    ] {
        let mut got = history();
        replay_thinking_blocks(template, &mut got);
        assert_eq!(got, history(), "{template}");
    }
}

/// The same through the template render.
#[test]
fn a_rendered_history_holds_the_reasoning() {
    let template = "{% for m in messages %}{% for b in m.content %}{% if b.type == 'thinking' %}\
                    [THINK]{{ b.thinking }}[/THINK]{% else %}{{ b.text }}{% endif %}{% endfor %}\
                    {% endfor %}";
    let messages = vec![json!(
        {"role": "assistant", "content": "a", "reasoning_content": "why"}
    )];
    let out = crate::render_template(template, messages, Value::Null, "", "", false, true)
        .expect("renders");
    assert_eq!(out, "[THINK]why[/THINK]a");
}

/// A message whose content is already blocks keeps them, after the reasoning.
#[test]
fn replayed_reasoning_keeps_content_blocks() {
    let mut got = vec![json!({"role": "assistant", "reasoning_content": "why",
        "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})];
    replay_thinking_blocks("[THINK] 'thinking'", &mut got);
    assert_eq!(
        got[0]["content"],
        json!([
            {"type": "thinking", "thinking": "why"},
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
        ])
    );
}
