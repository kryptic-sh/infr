use serde_json::{Value, json};

use super::*;
use crate::ToolCall;
use crate::probe::PROBE_RETRY_DELAY;
use crate::template::{message_to_json, render_template};

const QWEN3: &str = include_str!("../tests/fixtures/qwen3_chat_template.jinja");
const QWEN35: &str = include_str!("../tests/fixtures/qwen35_chat_template.jinja");

/// Every message where it stands.
const EVERY_MESSAGE: &str = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";

#[test]
fn a_template_that_renders_a_later_system_message_in_place_takes_it() {
    for template in [EVERY_MESSAGE, QWEN3] {
        assert_eq!(takes_later_system(template), Some(true), "{template:.40}");
    }
}

#[test]
fn a_template_that_raises_on_a_later_system_message_does_not_take_it() {
    let raises = "{% for m in messages %}\
        {% if m.role == 'system' and not loop.first %}{{ raise_exception('first') }}{% endif %}\
        {{ m.content }}{% endfor %}";
    // An error that is no `raise_exception` of the template's.
    let fails = "{% for m in messages %}\
        {% if m.role == 'system' %}{{ m.content.no_such_method() }}{% endif %}\
        {{ m.content }}{% endfor %}";
    for template in [raises, fails, QWEN35] {
        assert_eq!(takes_later_system(template), Some(false), "{template:.60}");
    }
}

#[test]
fn a_template_that_drops_a_later_system_message_does_not_take_it() {
    let drops = "{% for m in messages %}{% if m.role != 'system' or loop.first %}\
        {{ m.content }}{% endif %}{% endfor %}";
    assert_eq!(takes_later_system(drops), Some(false));
}

#[test]
fn a_template_that_moves_a_system_message_to_the_front_does_not_take_it() {
    let moves = "{% for m in messages if m.role == 'system' %}{{ m.content }}{% endfor %}\
        {% for m in messages if m.role != 'system' %}{{ m.content }}{% endfor %}";
    // It also leaves a copy where the message stood.
    let copies = format!(
        "{{% for m in messages if m.role == 'system' %}}{{{{ m.content }}}}\
        {{% endfor %}}{EVERY_MESSAGE}"
    );
    for template in [moves, &copies] {
        assert_eq!(takes_later_system(template), Some(false), "{template}");
    }
}

#[test]
fn a_template_that_insists_on_an_assistant_s_reasoning_gets_a_verdict() {
    let insists = "{% for m in messages %}{% if m.role == 'assistant' and not m.reasoning_content %}\
        {{ raise_exception('no reasoning') }}{% endif %}{{ m.content }}{% endfor %}";
    assert_eq!(takes_later_system(insists), Some(true));
}

#[test]
fn a_template_that_renders_no_tool_result_does_not_show_it() {
    let hides =
        "{% for m in messages %}{% if m.role != 'tool' %}{{ m.content }}{% endif %}{% endfor %}";
    assert_eq!(renders_tool_result(hides), Some(false));
    for template in [EVERY_MESSAGE, QWEN3, QWEN35] {
        assert_eq!(renders_tool_result(template), Some(true), "{template:.60}");
    }
    for template in ["{{ raise_exception('no') }}", "{% if %}"] {
        assert_eq!(renders_tool_result(template), None, "{template}");
    }
}

/// A template that drops a tool result after a system message, as gemma-4's scan does: only
/// tool results directly after their call, or after another tool result of the same call, render.
const DROPS_A_PARTED_TOOL_RESULT: &str = "{% set ns = namespace(ok=false) %}\
    {% for m in messages %}\
    {% if m.role == 'assistant' %}\
    {% if m.tool_calls %}{% set ns.ok = true %}{% else %}{% set ns.ok = false %}{% endif %}\
    {{ m.content }}\
    {% elif m.role == 'tool' %}\
    {% if ns.ok %}{{ m.content }}{% endif %}\
    {% else %}\
    {% set ns.ok = false %}{{ m.content }}{% endif %}{% endfor %}";

#[test]
fn a_template_that_drops_a_tool_result_after_a_system_message_does_not_render_it_across_one() {
    assert_eq!(renders_tool_result(DROPS_A_PARTED_TOOL_RESULT), Some(true));
    assert_eq!(
        renders_tool_result_across_system(DROPS_A_PARTED_TOOL_RESULT),
        Some(false)
    );
    for template in [EVERY_MESSAGE, QWEN3] {
        assert_eq!(
            renders_tool_result_across_system(template),
            Some(true),
            "{template:.60}"
        );
    }
    assert_eq!(renders_tool_result_across_system(QWEN35), None);
}

#[test]
fn a_template_that_fails_on_every_conversation_is_not_known() {
    for template in [
        "{{ raise_exception('no') }}",
        "{{ no_such_function() }}",
        "{% if %}",
    ] {
        assert_eq!(takes_later_system(template), None, "{template}");
    }
}

#[test]
fn a_probe_with_no_answer_is_tried_again_after_a_while() {
    let cache = Cache::default();
    let start = Instant::now();
    let unanswered = || RenderError {
        message: "the render took too long".into(),
        raised: None,
        transient: true,
    };
    assert_eq!(takes_in(&cache, "t", start, |_, _| Err(unanswered())), None);
    let prompt = || Ok(CONVERSATION.map(|(_, text)| text).join(" "));
    let soon = start + PROBE_RETRY_DELAY / 2;
    assert_eq!(takes_in(&cache, "t", soon, |_, _| prompt()), None);
    let later = start + PROBE_RETRY_DELAY;
    assert_eq!(takes_in(&cache, "t", later, |_, _| prompt()), Some(true));
    // Kept: no render is asked for again.
    let none = |_, _| panic!("probed again");
    assert_eq!(takes_in(&cache, "t", later, none), Some(true));
}

fn message(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
        ..ChatMessage::default()
    }
}

fn calling(reasoning: &str, city: &str) -> ChatMessage {
    ChatMessage {
        reasoning_content: Some(reasoning.into()),
        tool_calls: Some(vec![ToolCall {
            name: "weather".into(),
            arguments: json!({"city": city}),
            id: Some("call".into()),
            arguments_not_json: false,
        }]),
        ..message("assistant", "")
    }
}

fn texts(messages: &[ChatMessage]) -> Vec<(&str, &str)> {
    messages
        .iter()
        .map(|m| (m.role.as_str(), m.content.as_str()))
        .collect()
}

/// The fold as the chat route asks for it.
fn folded_on_chat(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    fold_system_messages(messages, UserTurnAfterToolNote::StaysApart, true)
}

#[test]
fn a_system_message_is_folded_into_the_turn_beside_it_in_the_order_written() {
    let folded = folded_on_chat(&[
        message("system", "lead"),
        message("system", "lead too"),
        message("user", "u1"),
        message("system", "after user"),
        message("user", "u1 more"),
        calling("r", "Pula"),
        message("system", "after assistant"),
        message("tool", "sun"),
        message("system", "after tool"),
        message("tool", "rain"),
        message("system", "after second tool"),
        message("assistant", "a"),
        message("system", "s1"),
        message("system", "s2"),
        message("user", "u2"),
    ]);
    assert_eq!(
        texts(&folded),
        [
            ("system", "lead\n\nlead too"),
            ("user", "u1\n\n<system>\nafter user\n</system>\n\nu1 more"),
            ("assistant", ""),
            (
                "tool",
                "<system>\nafter assistant\n</system>\n\nsun\n\n<system>\nafter tool\n</system>"
            ),
            ("tool", "rain\n\n<system>\nafter second tool\n</system>"),
            ("assistant", "a"),
            (
                "user",
                "<system>\ns1\n</system>\n\n<system>\ns2\n</system>\n\nu2"
            ),
        ]
    );
    assert!(folded[2].tool_calls.is_some());
    assert_eq!(folded[2].reasoning_content.as_deref(), Some("r"));
}

#[test]
fn a_system_message_between_two_assistant_turns_is_a_user_turn_of_its_own() {
    let folded = folded_on_chat(&[
        message("user", "q"),
        message("assistant", "a1"),
        message("system", "s"),
        message("assistant", "a2"),
        message("user", "q2"),
    ]);
    assert_eq!(
        texts(&folded),
        [
            ("user", "q"),
            ("assistant", "a1"),
            ("user", "<system>\ns\n</system>"),
            ("assistant", "a2"),
            ("user", "q2"),
        ]
    );
}

#[test]
fn a_system_message_with_no_turn_to_join_is_kept() {
    let folded = folded_on_chat(&[message("assistant", "a"), message("system", "s")]);
    assert_eq!(
        texts(&folded),
        [("assistant", "a"), ("user", "<system>\ns\n</system>")]
    );
}

#[test]
fn a_developer_message_is_folded_as_a_system_message_is() {
    let folded = folded_on_chat(&[
        message("developer", "lead"),
        message("system", "lead too"),
        message("user", "u1"),
        message("developer", "after user"),
        message("assistant", "a"),
        message("developer", "after assistant"),
        message("user", "u2"),
    ]);
    assert_eq!(
        texts(&folded),
        [
            ("developer", "lead\n\nlead too"),
            ("user", "u1\n\n<system>\nafter user\n</system>"),
            ("assistant", "a"),
            ("user", "<system>\nafter assistant\n</system>\n\nu2"),
        ]
    );
}

#[test]
fn a_later_system_message_without_text_puts_nothing_in_the_prompt() {
    let folded = folded_on_chat(&[
        message("user", "u1"),
        message("system", ""),
        message("assistant", "a"),
        message("developer", ""),
    ]);
    assert_eq!(texts(&folded), [("user", "u1"), ("assistant", "a")]);
}

#[test]
fn a_user_turn_after_a_noted_tool_result_joins_it_only_where_asked() {
    let messages = [
        message("user", "u1"),
        calling("r", "Pula"),
        message("tool", "sun"),
        message("system", "s"),
        message("user", "u2"),
    ];
    let folded = fold_system_messages(&messages, UserTurnAfterToolNote::StaysApart, true);
    assert_eq!(
        texts(&folded)[2..],
        [("tool", "sun\n\n<system>\ns\n</system>"), ("user", "u2")]
    );
    let folded = fold_system_messages(&messages, UserTurnAfterToolNote::JoinsToolResult, true);
    assert_eq!(
        texts(&folded)[2..],
        [("tool", "sun\n\n<system>\ns\n</system>\n\nu2")]
    );
}

/// Apart, a template that insists on alternating roles would refuse them.
#[test]
fn user_turns_that_directly_follow_a_joined_one_join_too() {
    let folded = folded_on_chat(&[
        message("user", "u1"),
        message("system", "s"),
        message("user", "u2"),
        message("user", "u3"),
    ]);
    assert_eq!(
        texts(&folded),
        [("user", "u1\n\n<system>\ns\n</system>\n\nu2\n\nu3")]
    );
}

/// Where the template renders no tool result, a note waits for a user turn rather than going
/// into the result, or becomes one where none follows.
#[test]
fn a_note_after_a_hidden_tool_result_waits_for_a_user_turn_or_becomes_one() {
    let system = |content: &str| format!("<system>\n{content}\n</system>");
    for after_tool in [
        UserTurnAfterToolNote::StaysApart,
        UserTurnAfterToolNote::JoinsToolResult,
    ] {
        let messages = [
            message("user", "u1"),
            calling("r", "Pula"),
            message("tool", "sun"),
            message("system", "s"),
            message("tool", "rain"),
        ];
        assert_eq!(
            texts(&fold_system_messages(&messages, after_tool, false)),
            [
                ("user", "u1"),
                ("assistant", ""),
                ("tool", "sun"),
                ("tool", "rain"),
                ("user", system("s").as_str()),
            ],
            "{after_tool:?}"
        );
        let messages = [
            message("user", "u1"),
            calling("r", "Pula"),
            message("tool", "sun"),
            message("system", "s"),
            message("user", "u2"),
        ];
        assert_eq!(
            texts(&fold_system_messages(&messages, after_tool, false))[2..],
            [
                ("tool", "sun"),
                ("user", format!("{}\n\nu2", system("s")).as_str()),
            ],
            "{after_tool:?}"
        );
        let messages = [
            message("user", "u1"),
            calling("r", "Pula"),
            message("system", "s"),
            message("tool", "sun"),
            message("user", "u2"),
        ];
        assert_eq!(
            texts(&fold_system_messages(&messages, after_tool, false))[2..],
            [
                ("tool", "sun"),
                ("user", format!("{}\n\nu2", system("s")).as_str()),
            ],
            "{after_tool:?}"
        );
    }
}

/// Only the system message that parts a tool result from its call is folded; the other later
/// system messages stay where the template renders them.
#[test]
fn a_system_message_in_a_tool_exchange_is_folded_into_the_result_beside_it() {
    let messages = [
        message("user", "u1"),
        calling("r", "Pula"),
        message("system", "before result"),
        message("tool", "sun"),
        message("system", "between results"),
        message("tool", "rain"),
        message("system", "after results"),
        message("user", "u2"),
        message("system", "after user"),
        message("user", "u3"),
    ];
    let folded = fold_system_messages_in_tool_exchanges(&messages);
    assert_eq!(
        texts(&folded),
        [
            ("user", "u1"),
            ("assistant", ""),
            (
                "tool",
                "<system>\nbefore result\n</system>\n\nsun\n\n<system>\n\
                 between results\n</system>"
            ),
            ("tool", "rain"),
            ("system", "after results"),
            ("user", "u2"),
            ("system", "after user"),
            ("user", "u3"),
        ]
    );
    assert!(folded[1].tool_calls.is_some());
    assert_eq!(folded[1].reasoning_content.as_deref(), Some("r"));
}

/// The note parts the first result from the second, not from the user turn.
#[test]
fn a_user_turn_after_a_second_tool_result_is_not_joined_to_it() {
    let messages = [
        message("user", "u1"),
        calling("r", "Pula"),
        message("tool", "sun"),
        message("system", "s"),
        message("tool", "rain"),
        message("user", "u2"),
    ];
    for after_tool in [
        UserTurnAfterToolNote::StaysApart,
        UserTurnAfterToolNote::JoinsToolResult,
    ] {
        assert_eq!(
            texts(&fold_system_messages(&messages, after_tool, true))[2..],
            [
                ("tool", "sun\n\n<system>\ns\n</system>"),
                ("tool", "rain"),
                ("user", "u2")
            ],
            "{after_tool:?}"
        );
    }
}

/// A conversation as a client resends it, turn by turn: a tool loop, a system message at each
/// kind of place, and then a new question.
fn turns() -> [Vec<ChatMessage>; 4] {
    let first = vec![
        message("system", "lead"),
        message("user", "What is the weather?"),
        message("system", "note one"),
    ];
    let mut second = first.clone();
    second.extend([
        calling("Look.", "Pula"),
        message("system", "note two"),
        message("tool", "sun"),
    ]);
    let mut third = second.clone();
    third.extend([
        calling("Again.", "Rijeka"),
        message("tool", "rain"),
        message("system", "note three"),
    ]);
    let mut fourth = third.clone();
    fourth.extend([
        message("assistant", "Sun, then rain."),
        message("system", "note four"),
        message("user", "And tomorrow?"),
    ]);
    [first, second, third, fourth]
}

/// The turn a system message between two assistant turns becomes stays where it is, as what
/// follows it grows.
#[test]
fn a_prompt_with_a_system_message_between_assistant_turns_only_grows() {
    let first = vec![
        message("system", "lead"),
        message("user", "What is the weather?"),
    ];
    let mut second = first.clone();
    second.extend([
        calling("Look.", "Pula"),
        message("system", "between"),
        calling("Again.", "Rijeka"),
        message("tool", "rain"),
    ]);
    let mut third = second.clone();
    third.extend([calling("Once more.", "Split"), message("tool", "sun")]);
    for template in [QWEN3, QWEN35] {
        let [first, second, third] =
            [&first, &second, &third].map(|m| history(template, &folded_on_chat(m)));
        assert!(second.starts_with(&first), "{first:?} {second:?}");
        assert!(third.starts_with(&second), "{second:?} {third:?}");
        let at = |text: &str| third.find(text).expect(text);
        assert!(
            at("Pula") < at("between") && at("between") < at("Rijeka"),
            "{third}"
        );
    }
}

/// `messages` through `template`, without the opening of the reply that is to come.
fn history(template: &str, messages: &[ChatMessage]) -> String {
    let messages: Vec<Value> = messages.iter().map(message_to_json).collect();
    render_template(template, messages, Value::Null, "", "", false, true).expect("renders")
}

fn without_system(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let later = messages.iter().skip(1).filter(|m| m.role != SYSTEM);
    messages.iter().take(1).chain(later).cloned().collect()
}

/// Every turn of a tool loop is rendered as the start of the next, so a cache of the prompt
/// stays good, folded or not.
#[test]
fn a_tool_loop_s_prompt_only_grows_with_the_system_messages_it_is_sent() {
    let [first, second, third, _] = turns();
    for (name, template, fold) in [
        ("Qwen3.5 folded", QWEN35, true),
        ("Qwen3 folded", QWEN3, true),
        ("Qwen3 as sent", QWEN3, false),
    ] {
        let render = |messages: &[ChatMessage]| match fold {
            true => history(template, &folded_on_chat(messages)),
            false => history(template, messages),
        };
        let [first, second, third] = [&first, &second, &third].map(|m| render(m));
        assert!(second.starts_with(&first), "{name}: {first:?} {second:?}");
        assert!(third.starts_with(&second), "{name}: {second:?} {third:?}");
        for note in ["note one", "note two", "note three"] {
            assert!(third.contains(note), "{name}: {note}");
        }
    }
}

/// A new question makes these templates drop the reasoning of the turns before it, with system
/// messages or without: what stood before the earlier question's answer stays.
#[test]
fn a_new_question_keeps_the_prompt_up_to_where_the_template_itself_changes_it() {
    let [first, _, third, fourth] = turns();
    for (name, template, fold) in [
        ("Qwen3.5 folded", QWEN35, true),
        ("Qwen3 folded", QWEN3, true),
        ("Qwen3 as sent", QWEN3, false),
    ] {
        let render = |messages: &[ChatMessage]| match fold {
            true => history(template, &folded_on_chat(messages)),
            false => history(template, messages),
        };
        assert!(render(&fourth).starts_with(&render(&first)), "{name}");
        let bare = [&third, &fourth].map(|m| history(template, &without_system(m)));
        assert!(!bare[1].starts_with(&bare[0]), "{name}: the template's own");
    }
}
