//! Regression tests: a conversation with tool definitions, a replayed assistant tool call and a
//! tool result renders, through real chat templates, byte for byte what llama.cpp renders.
//!
//! The templates are `tokenizer.chat_template` extracted verbatim from the GGUFs
//! (unsloth/Qwen3-0.6B-GGUF, unsloth/Qwen3.5-0.8B-GGUF, unsloth/Llama-3.2-1B-Instruct-GGUF). Each
//! `*_tools_reference.txt` is what llama.cpp's `test-chat-template --no-common` (at 5676dfbe0)
//! wrote for that template with the same variables as [`render`] passes, `\r\n` turned back into
//! `\n` (the tool writes its output file in text mode on Windows). The tool definitions use the
//! key order llama.cpp's server gives them (`type`, then `function` with `name`, `description`,
//! `parameters`), and their `tojson` output is where infr used to differ: compact JSON where the
//! reference writes Python's `", "` and `": "` separators.

use infr_chat::render_template;
use serde_json::{Value, json};

fn tools() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city — Zürich, 東京 <b>bold</b> & \"quoted\" 'single'",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        "days": {"type": "integer", "minimum": 1, "maximum": 7, "default": 1.0},
                        "detail": {
                            "type": "object",
                            "properties": {
                                "hourly": {"type": "boolean"},
                                "threshold": {"type": "number"}
                            }
                        }
                    },
                    "required": ["city"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["query"]
                }
            }
        }
    ])
}

fn messages() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "You are a helpful assistant."}),
        json!({"role": "user", "content": "What's the weather in Zürich?"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": {
                        "city": "Zürich",
                        "unit": "celsius",
                        "days": 3,
                        "detail": {"hourly": true, "threshold": 0.5},
                        "tags": ["a", "b"]
                    }
                },
                "id": "call_1"
            }]
        }),
        json!({
            "role": "tool",
            "content": "{\"temp\": 21.5, \"sky\": \"clear\"}",
            "tool_call_id": "call_1",
            "name": "get_weather"
        }),
        json!({"role": "user", "content": "Thanks"}),
    ]
}

fn render(template: &str) -> String {
    render_template(template, messages(), tools(), "<s>", "</s>", true, true).unwrap()
}

#[test]
fn qwen3_tools_prompt_matches_the_reference() {
    assert_eq!(
        render(include_str!("fixtures/qwen3_chat_template.jinja")),
        include_str!("fixtures/qwen3_tools_reference.txt")
    );
}

#[test]
fn qwen35_tools_prompt_matches_the_reference() {
    assert_eq!(
        render(include_str!("fixtures/qwen35_chat_template.jinja")),
        include_str!("fixtures/qwen35_tools_reference.txt")
    );
}

/// Today's date line as a bare `strftime_now` call with the Llama 3.x template's own format
/// writes it. What the function answers in a known time zone is `localtime`'s unit tests'
/// business; this is only the date to expect from the same call made by the template.
fn today_line() -> String {
    let today = render_template(
        "{{ strftime_now('%d %b %Y') }}",
        vec![],
        Value::Null,
        "",
        "",
        false,
        false,
    )
    .expect("a bare strftime_now renders");
    format!("Today Date: {today}\n")
}

/// The Llama 3.x template stamps today's date through `strftime_now` (`render_template` passes no
/// `date_string` to override it); the reference render was taken on the date written in it, so
/// that line is moved to the render's date before comparing. The date is read on both sides of the
/// render, so a run that crosses midnight still compares against the date the render used.
#[test]
fn llama3_tools_prompt_matches_the_reference() {
    const CAPTURED: &str = "Today Date: 13 Nov 2026\n";
    let want = include_str!("fixtures/llama3_tools_reference.txt");
    assert!(want.contains(CAPTURED), "the fixture's date line moved");
    let want_on = |date_line: &str| want.replace(CAPTURED, date_line);
    let before = today_line();
    let got = render(include_str!("fixtures/llama3_chat_template.jinja"));
    let after = today_line();
    if got != want_on(&after) {
        assert_eq!(got, want_on(&before));
    }
}

/// Multi-turn tool-call replay through [`ChatStream`] + `render_template` must reproduce Turn N's
/// rendered prompt plus its generated output verbatim as the prefix of Turn N+1's prompt (so KV
/// prefix caching reuses Turn N's reasoning and tool-call tokens instead of re-prefilling from a
/// whitespace or argument divergence).
#[test]
fn multi_turn_tool_replay_preserves_exact_prefix_across_templates() {
    use infr_chat::{ChatStream, Delta, OutputFormat, ToolSchemas, render_template_at};
    use std::time::{Duration, UNIX_EPOCH};

    let fixed_now = Some(UNIX_EPOCH + Duration::from_secs(1_730_000_000));
    let tool_schemas = ToolSchemas::from_tools(&tools());

    let run_stream = |prefill: Option<&str>, generated: &str| {
        let mut stream = ChatStream::new(Some(tool_schemas.clone()), true, OutputFormat::Tagged);
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
        let mut collect = |d: Delta| match d {
            Delta::Reasoning(r) => reasoning.push_str(&r),
            Delta::Content(c) => content.push_str(&c),
            Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
            Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
        };
        if let Some(p) = prefill {
            stream.push(p, &mut collect);
        }
        stream.push(generated, &mut collect);
        stream.finish(&mut collect);
        (reasoning, content, calls)
    };

    // 1. Qwen3: thinking + `\n\n` + Hermes JSON tool call (spaced JSON as trained).
    let qwen3 = include_str!("fixtures/qwen3_chat_template.jinja");
    let q3_turn1_msgs = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Weather in Zürich?"}),
    ];
    let q3_p1 = render_template_at(
        qwen3,
        q3_turn1_msgs.clone(),
        tools(),
        "",
        "<|im_end|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    let q3_gen1 = "<think>\nCheck Zürich weather.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Zürich\", \"unit\": \"celsius\", \"days\": 2}}\n</tool_call>";
    let (r, c, calls) = run_stream(None, q3_gen1);
    assert_eq!(c, "", "no spurious whitespace content before <tool_call>");
    assert_eq!(calls.len(), 1);
    let args_val: Value = serde_json::from_str(&calls[0].1).unwrap();
    let mut q3_turn2_msgs = q3_turn1_msgs;
    q3_turn2_msgs.push(json!({
        "role": "assistant",
        "content": c,
        "reasoning_content": r,
        "tool_calls": [{"id": "call12345", "type": "function", "function": {"name": calls[0].0, "arguments": args_val}}],
    }));
    q3_turn2_msgs.push(json!({"role": "tool", "tool_call_id": "call12345", "content": "21C"}));
    let q3_p2 = render_template_at(
        qwen3,
        q3_turn2_msgs,
        tools(),
        "",
        "<|im_end|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    let q3_expected_prefix = format!("{q3_p1}{q3_gen1}<|im_end|>\n");
    assert!(
        q3_p2.starts_with(&q3_expected_prefix),
        "Qwen3 Turn 2 diverged from Turn 1:\nexpected prefix:\n{q3_expected_prefix:?}\ngot:\n{q3_p2:?}"
    );

    // 2. Qwen3.5: prefilled `<think>\n` + reasoning + `\n\n` + XML tool call.
    let qwen35 = include_str!("fixtures/qwen35_chat_template.jinja");
    let q35_turn1_msgs = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Weather in Zürich?"}),
    ];
    let q35_p1 = render_template_at(
        qwen35,
        q35_turn1_msgs.clone(),
        tools(),
        "",
        "<|im_end|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    assert!(q35_p1.ends_with("<think>\n"));
    let q35_gen1 = "Check Zürich weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich\n</parameter>\n<parameter=days>\n2\n</parameter>\n<parameter=detail>\n{\"hourly\": true, \"threshold\": 0.5}\n</parameter>\n</function>\n</tool_call>";
    let (r, c, calls) = run_stream(Some("<think>"), q35_gen1);
    assert_eq!(c, "");
    assert_eq!(calls.len(), 1);
    let args_val: Value = serde_json::from_str(&calls[0].1).unwrap();
    let mut q35_turn2_msgs = q35_turn1_msgs;
    q35_turn2_msgs.push(json!({
        "role": "assistant",
        "content": c,
        "reasoning_content": r,
        "tool_calls": [{"id": "call12345", "type": "function", "function": {"name": calls[0].0, "arguments": args_val}}],
    }));
    q35_turn2_msgs.push(json!({"role": "tool", "tool_call_id": "call12345", "content": "21C"}));
    let q35_p2 = render_template_at(
        qwen35,
        q35_turn2_msgs,
        tools(),
        "",
        "<|im_end|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    let q35_expected_prefix = format!("{q35_p1}{q35_gen1}<|im_end|>\n");
    assert!(
        q35_p2.starts_with(&q35_expected_prefix),
        "Qwen3.5 Turn 2 diverged from Turn 1:\nexpected prefix:\n{q35_expected_prefix:?}\ngot:\n{q35_p2:?}"
    );

    // 3. Llama 3.x: bare JSON tool call (preserving key order + python tojson spacing).
    let llama3 = include_str!("fixtures/llama3_chat_template.jinja");
    let l3_turn1_msgs = vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "Weather in Zürich?"}),
    ];
    let l3_p1 = render_template_at(
        llama3,
        l3_turn1_msgs.clone(),
        tools(),
        "<|begin_of_text|>",
        "<|eot_id|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    let l3_gen1 =
        "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Zürich\", \"days\": 2}}";
    let (_r, c, calls) = run_stream(None, l3_gen1);
    assert_eq!(c, "");
    assert_eq!(calls.len(), 1);
    let args_val: Value = serde_json::from_str(&calls[0].1).unwrap();
    let mut l3_turn2_msgs = l3_turn1_msgs;
    l3_turn2_msgs.push(json!({
        "role": "assistant",
        "content": c,
        "tool_calls": [{"id": "call12345", "type": "function", "function": {"name": calls[0].0, "arguments": args_val}}],
    }));
    l3_turn2_msgs.push(json!({"role": "tool", "tool_call_id": "call12345", "content": "21C"}));
    let l3_p2 = render_template_at(
        llama3,
        l3_turn2_msgs,
        tools(),
        "<|begin_of_text|>",
        "<|eot_id|>",
        true,
        true,
        fixed_now,
    )
    .unwrap();
    let l3_expected_prefix = format!("{l3_p1}{l3_gen1}<|eot_id|>");
    assert!(
        l3_p2.starts_with(&l3_expected_prefix),
        "Llama3 Turn 2 diverged from Turn 1:\nexpected prefix:\n{l3_expected_prefix:?}\ngot:\n{l3_p2:?}"
    );
}
