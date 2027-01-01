//! Serving a model that marks its calls, reasoning and text with Cohere2MoE's control tokens
//! (North Code): its template, replies as the stream decodes them, each marker as its character,
//! and the refusals this build has no grammar for.

use super::*;
use infr_chat::{Delta, Marker, OutputFormat};

/// A template in North Code's shape: a user turn is a text block, the generation prompt opens
/// the reasoning block, and the calls' markers are the ones the comment names.
const TEMPLATE: &str = "{% for m in messages %}<|START_OF_TURN_TOKEN|><|USER_TOKEN|>\
                        <|START_TEXT|>{{ m.content }}<|END_TEXT|>{% endfor %}\
                        {% if add_generation_prompt %}<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>\
                        <|START_THINKING|>{% endif %}\
                        {# <|START_ACTION|>[{\"tool_name\": \"f\", \"parameters\": {}}]<|END_ACTION|> #}";

/// The format's control tokens, which the vocabulary has for its markers to be kept.
const SPECIALS: [&str; 8] = [
    "<|START_OF_TURN_TOKEN|>",
    "<|CHATBOT_TOKEN|>",
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
];

/// The markers as the stream decodes them.
const THINKING_END: &str = "\u{FDDD}";
const TEXT: &str = "\u{FDDE}";
const TEXT_END: &str = "\u{FDDF}";
const ACTION: &str = "\u{FDE0}";
const ACTION_END: &str = "\u{FDE1}";

/// A backend of a North Code model replying `reply`.
fn backend(reply: &[&'static str]) -> ScriptBackend {
    let gguf = chat_gguf_with_tokens(TEMPLATE, &SPECIALS);
    ScriptBackend::over(gguf, true, reply)
}

/// A call as the stream decodes it.
const CALL: [&str; 3] = [
    ACTION,
    "[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}]",
    ACTION_END,
];

/// Reasoning `why stop` then the answer `Paris stop`, after the prompt's own reasoning opener.
const ANSWER: [&str; 5] = ["why stop", THINKING_END, TEXT, "Paris stop", TEXT_END];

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
            Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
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
fn a_marked_call_is_a_call() {
    let be = backend(&CALL);
    let (reasoning, content, calls, _) =
        read(&be, Some(&weather_tools()), None, &params_with(None));
    assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
    assert_eq!(
        calls,
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
    );
}

/// The template's generation prompt opens the reasoning block, and the reply continues it: the
/// reasoning and the text come apart, and only the reasoning's token counts.
#[test]
fn a_reply_is_split_into_its_reasoning_and_text_and_counts_its_reasoning() {
    let be = backend(&ANSWER);
    let (reasoning, content, calls, outcome) = read(&be, None, None, &params_with(None));
    assert_eq!(
        (reasoning.as_str(), content.as_str()),
        ("why stop", "Paris stop")
    );
    assert!(calls.is_empty());
    assert_eq!(outcome.reasoning_tokens, 1);
    assert!(
        prompt(&be).ends_with("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>"),
        "{}",
        prompt(&be)
    );
}

/// A Cohere2MoE reply's markers reach the stream: they are the format's, never stripped text.
#[test]
fn a_reply_piece_keeps_the_format_s_markers() {
    let piece = format!("{ACTION}[{{\"tool_name\": \"f\"}}]{ACTION_END}");
    assert_eq!(
        super::super::reply::reply_piece(OutputFormat::Cohere2Moe, &piece),
        piece
    );
    assert!(
        super::super::reply::reply_piece(OutputFormat::Tagged, &piece)
            .chars()
            .all(|c| Marker::from_char(c).is_none())
    );
}

/// The call a forced body holds is read back from the format's opener, the action block's end
/// marker last.
#[test]
fn a_forced_call_is_read_back_from_its_opener() {
    let declared = infr_chat::ToolSchemas::from_tools(&weather_tools());
    let body = format!(
        "[{{\"tool_call_id\": 0, \"tool_name\": \"get_weather\", \
         \"parameters\": {{\"city\": \"Oslo\"}}}}]{ACTION_END}"
    );
    let (name, arguments) =
        super::super::reply::forced_call(OutputFormat::Cohere2Moe, &body, &declared)
            .expect("a call");
    assert_eq!(name, "get_weather");
    assert_eq!(arguments, r#"{"city":"Oslo"}"#);
    // The end marker is the end of the block: without it the body holds no call.
    let unterminated = body.trim_end_matches(ACTION_END);
    assert!(
        super::super::reply::forced_call(OutputFormat::Cohere2Moe, unterminated, &declared)
            .is_none()
    );
}

/// A forced `tool_choice` and a `response_format` reply, with callable tools or without, are
/// refused: the format has no tool-call grammar yet.
#[test]
fn a_constrained_reply_is_refused_for_having_no_grammar() {
    let be = backend(&CALL);
    let refused = run_chat(
        &be,
        &user_hi(),
        Some(&weather_tools()),
        Some(&infr_chat::ToolChoice::Required),
        &params_with(None),
        &Default::default(),
        &mut |_| {},
    )
    .expect_err("no grammar for the format");
    let refused = refused
        .downcast_ref::<infr_server::ParamError>()
        .expect("a param refusal");
    assert_eq!(refused.param, "tool_choice", "{refused:?}");
    assert!(refused.message.contains("tool-call grammar"), "{refused:?}");

    for tools in [Some(weather_tools()), None] {
        let be = backend(&CALL);
        let refused = run_chat(
            &be,
            &user_hi(),
            tools.as_ref(),
            None,
            &params_with(Some(infr_server::ResponseFormat::JsonObject)),
            &Default::default(),
            &mut |_| {},
        )
        .expect_err("no grammar for the format");
        let refused = refused
            .downcast_ref::<infr_server::ParamError>()
            .expect("a param refusal");
        assert_eq!(refused.param, "response_format", "{refused:?}");
        assert!(refused.message.contains("tool-call grammar"), "{refused:?}");
    }
}

/// The input of a forced Responses API `custom` tool is the reply's own text: the format's
/// markers are the reader's, and no marker character is part of anything sent.
#[test]
fn a_forced_custom_tool_gets_the_reply_text_without_markers() {
    use infr_chat::{CustomTool, CustomToolFormat, GrammarSyntax, ToolChoice};

    /// The tool's text, which the reply ends with its text block's marker.
    const PATCH: &str = "*** Begin Patch\nhello\n*** End Patch";

    for (format, constrained) in [
        (CustomToolFormat::Text, false),
        (
            CustomToolFormat::Grammar {
                syntax: GrammarSyntax::Regex,
                definition: r"[\s\S]*".into(),
            },
            true,
        ),
    ] {
        let be = backend(&[PATCH, TEXT_END]);
        let be = if constrained { be.constrained() } else { be };
        let params = infr_server::GenParams {
            custom_tools: vec![CustomTool {
                name: "apply_patch".into(),
                format,
            }],
            ..Default::default()
        };
        let mut emitted = Vec::new();
        let outcome = run_chat(
            &be,
            &user_hi(),
            Some(&weather_tools()),
            Some(&ToolChoice::Custom("apply_patch".into())),
            &params,
            &Default::default(),
            &mut |d| emitted.push(d),
        )
        .expect("a custom call");
        assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
        match &emitted[..] {
            [Delta::CustomToolCall { name, input }] => {
                assert_eq!(name, "apply_patch");
                assert_eq!(input, PATCH);
                assert!(
                    input.chars().all(|c| Marker::from_char(c).is_none()),
                    "{input:?}"
                );
            }
            other => panic!("expected one custom call: {other:?}"),
        }
        assert!(prompt(&be).ends_with("<|START_TEXT|>"), "{}", prompt(&be));
    }
}
