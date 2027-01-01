//! Serving a model that marks its calls, reasoning and text with Cohere2MoE's control tokens
//! (North Code): its template, replies as the stream decodes them, each marker as its character,
//! and the replies its grammars hold the model to.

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
    let calls = super::super::reply::forced_calls(OutputFormat::Cohere2Moe, &body, &declared);
    assert_eq!(
        calls,
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
    );
    // The end marker is the end of the block: without it the body holds no call.
    let unterminated = body.trim_end_matches(ACTION_END);
    assert!(
        super::super::reply::forced_calls(OutputFormat::Cohere2Moe, unterminated, &declared)
            .is_empty()
    );
}

/// A forced call is primed with the action block's opener and read back from what follows it.
#[test]
fn a_forced_call_is_primed_with_the_action_marker_and_read_back() {
    let be = backend(&[
        "[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \
         \"parameters\": {\"city\": \"Oslo\"}}]",
        ACTION_END,
    ]);
    let (reasoning, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        Some(infr_chat::ToolChoice::Required),
        &params_with(None),
    );
    assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
    assert_eq!(
        calls,
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
    );
    assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
    assert!(prompt(&be).ends_with("<|START_ACTION|>"), "{}", prompt(&be));
}

/// With `parallel_tool_calls` allowed, every call the action block holds goes out, in the order the
/// model wrote them.
#[test]
fn a_forced_call_that_holds_several_goes_out_whole() {
    let be = backend(&[
        "[{\"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}, ",
        "{\"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Rome\"}}]",
        ACTION_END,
    ]);
    let (_, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        Some(infr_chat::ToolChoice::Required),
        &params_with(None),
    );
    assert_eq!(content, "");
    assert_eq!(
        calls,
        [
            ("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned()),
            ("get_weather".to_owned(), r#"{"city":"Rome"}"#.to_owned()),
        ]
    );
    assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
}

/// `parallel_tool_calls: false` reaches the grammar the server builds for a forced call: the
/// request's `single_tool_call` is forwarded to it, so the array takes one call and refuses a
/// second.
#[test]
fn a_forced_call_takes_one_call_when_parallel_tool_calls_is_off() {
    let be = backend(&[]);
    let call = |city: &str| {
        format!("{{\"tool_name\": \"get_weather\", \"parameters\": {{\"city\": \"{city}\"}}}}")
    };
    let one = format!("[{}]", call("Oslo"));
    let two = format!("[{}]", [call("Oslo"), call("Rome")].join(", "));
    // Whether the constraint `prepare` builds takes that block and may then stop.
    let takes = |single: bool, body: &str| {
        let params = infr_server::GenParams {
            single_tool_call: single,
            ..params_with(None)
        };
        let prepared = prepare(
            &be,
            &user_hi(),
            Some(&weather_tools()),
            Some(&infr_chat::ToolChoice::Required),
            &params,
        )
        .expect("prepared");
        let Plan::ForcedTool(mut constraint) = prepared.plan else {
            panic!("a forced call is constrained");
        };
        let mut ids = be.renderer().encode_ids(body).expect("tokens");
        ids.extend(be.renderer().encode_ids("<|END_ACTION|>").expect("tokens"));
        ids.into_iter()
            .all(|id| constraint.try_accept(id).unwrap_or(false))
            && constraint.accepting().unwrap_or(false)
    };
    assert!(takes(false, &two), "two calls, parallel_tool_calls on");
    assert!(!takes(true, &two), "two calls, parallel_tool_calls off");
    assert!(takes(true, &one), "one call, parallel_tool_calls off");
}

/// A `response_format` reply is the JSON answer: bare, the prompt holding the text block's opener,
/// when no tool may be called, and inside the text markers the grammar writes when one may.
#[test]
fn a_response_format_reply_is_the_json_answer() {
    let format = infr_server::ResponseFormat::JsonObject;
    let be = backend(&["{\"a\"", ": 1}"]);
    let (reasoning, content, calls, _) = read(&be, None, None, &params_with(Some(format.clone())));
    assert_eq!((reasoning.as_str(), content.as_str()), ("", "{\"a\": 1}"));
    assert!(calls.is_empty());
    assert!(prompt(&be).ends_with("<|START_TEXT|>"), "{}", prompt(&be));

    // With callable tools the grammar writes the markers itself, and none reaches content.
    let be = backend(&[TEXT, "{\"a\": 1}", TEXT_END]);
    let (_, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(format)),
    );
    assert_eq!(content, "{\"a\": 1}");
    assert!(calls.is_empty());
    assert_eq!(outcome.finish, infr_server::Finish::Stop);
    assert!(!prompt(&be).ends_with("<|START_TEXT|>"), "{}", prompt(&be));
}

/// A `response_format` reply may call instead: the action block's calls fire and no text goes out.
#[test]
fn a_response_format_reply_that_calls_fires_its_calls() {
    let be = backend(&CALL);
    let (reasoning, content, calls, outcome) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(infr_server::ResponseFormat::JsonObject)),
    );
    assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
    assert_eq!(
        calls,
        [("get_weather".to_owned(), r#"{"city":"Oslo"}"#.to_owned())]
    );
    assert_eq!(outcome.finish, infr_server::Finish::ToolCalls);
}

/// A marker's spelling written as text is text: only the control token's own character is the
/// reader's, and no marker character is part of anything sent.
#[test]
fn a_marker_s_spelling_in_the_answer_is_text() {
    let be = backend(&[
        TEXT,
        "{\"a\": \"<|START_ACTION|>",
        "<|END_ACTION|>\"}",
        TEXT_END,
    ]);
    let (_, content, _, _) = read(
        &be,
        Some(&weather_tools()),
        None,
        &params_with(Some(infr_server::ResponseFormat::JsonObject)),
    );
    assert_eq!(content, "{\"a\": \"<|START_ACTION|><|END_ACTION|>\"}");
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
