//! The call and answer grammars of a Cohere2MoE model (North Code): the calls' array between its
//! action markers, and the `response_format` answer between its text markers or the calls between
//! theirs.

use crate::grammar::{Constraint, GrammarRejected, ToolConstrainer};
use crate::marker_tests::cohere_tokenizer;
use infr_chat::{OutputFormat, ToolChoice, ToolSchemas};
use serde_json::{Value, json};
use tknz::{TokenId, Tokenizer};

/// The action block's end marker, which closes what a forced grammar writes.
const ACTION_END: &str = "<|END_ACTION|>";

/// One whole action block, as a `response_format` reply's call branch writes it.
const ACTION_BLOCK: &str = "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \
                            \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}]<|END_ACTION|>";

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false,
        }}},
        {"type": "function", "function": {"name": "list"}}
    ])
}

fn constrainer() -> (Tokenizer, usize, Vec<u32>, ToolConstrainer) {
    let tokenizer = cohere_tokenizer();
    let vocab = tokenizer.vocab_size();
    let eos = vec![tokenizer.token_to_id("</s>").expect("eos").as_u32()];
    let format = OutputFormat::Cohere2Moe;
    (tokenizer, vocab, eos, ToolConstrainer::for_format(format))
}

/// Whether the grammar takes every token of `text` and may then stop.
fn takes(constraint: &mut Constraint, tokenizer: &Tokenizer, text: &str) -> bool {
    let ids: Vec<u32> = tokenizer
        .encode(text, false)
        .unwrap()
        .into_iter()
        .map(TokenId::as_u32)
        .collect();
    ids.into_iter().all(|id| constraint.try_accept(id).unwrap()) && constraint.accepting().unwrap()
}

/// The forced call is the array of `{"tool_call_id", "tool_name", "parameters"}` objects and the
/// action block's end marker: `<|START_ACTION|>` is the prompt's primer.
#[test]
fn a_forced_call_is_the_calls_array_between_the_action_markers() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let forced = |choice, single| {
        tools_of
            .constraint(&tok, vocab, &eos, Some(&tools()), Some(&choice), single)
            .unwrap()
            .expect("forced")
    };
    for (reply, ok) in [
        // The id is optional, a string or a number, and the parameters may be absent.
        (
            "[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": \
             {\"city\": \"Oslo\"}}]<|END_ACTION|>",
            true,
        ),
        (
            "[{\"tool_name\": \"list\", \"parameters\": {}}]<|END_ACTION|>",
            true,
        ),
        (
            "[{\"tool_call_id\": 0, \"tool_name\": \"list\", \"parameters\": {}}]<|END_ACTION|>",
            true,
        ),
        // A tool the request did not declare, a parameter the schema forbids, a key out of the
        // template's order, something that is no array, no end marker, and the marker the prompt
        // already holds.
        (
            "[{\"tool_name\": \"rm_rf\", \"parameters\": {}}]<|END_ACTION|>",
            false,
        ),
        (
            "[{\"tool_name\": \"get_weather\", \"parameters\": {\"town\": \"Oslo\"}}]\
             <|END_ACTION|>",
            false,
        ),
        (
            "[{\"parameters\": {}, \"tool_name\": \"list\"}]<|END_ACTION|>",
            false,
        ),
        (
            "{\"tool_name\": \"list\", \"parameters\": {}}<|END_ACTION|>",
            false,
        ),
        ("[{\"tool_name\": \"list\", \"parameters\": {}}]", false),
        (
            "<|START_ACTION|>[{\"tool_name\": \"list\", \"parameters\": {}}]<|END_ACTION|>",
            false,
        ),
    ] {
        assert_eq!(
            takes(&mut forced(ToolChoice::Required, false), &tok, reply),
            ok,
            "{reply}"
        );
    }
    let mut named = forced(ToolChoice::Function("list".into()), false);
    assert!(!takes(
        &mut named,
        &tok,
        "[{\"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}]\
         <|END_ACTION|>"
    ));
}

/// `parallel_tool_calls`: a forced call writes one, or several when the request allows them.
#[test]
fn a_forced_call_is_one_or_several_as_parallel_tool_calls_says() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let call = |name: &str, params: &str| {
        format!("{{\"tool_name\": \"{name}\", \"parameters\": {params}}}")
    };
    let two = format!(
        "[{}, {}]{ACTION_END}",
        call("list", "{}"),
        call("get_weather", "{\"city\": \"Oslo\"}")
    );
    let forced = |single| {
        tools_of
            .constraint(
                &tok,
                vocab,
                &eos,
                Some(&tools()),
                Some(&ToolChoice::Required),
                single,
            )
            .unwrap()
            .expect("forced")
    };
    for (single, reply, ok) in [
        (false, two.clone(), true),
        (false, format!("[]{ACTION_END}"), false),
        (true, two, false),
        (true, format!("[{}]{ACTION_END}", call("list", "{}")), true),
    ] {
        assert_eq!(
            takes(&mut forced(single), &tok, &reply),
            ok,
            "single {single}: {reply}"
        );
    }
}

/// A `response_format` reply with callable tools is the JSON answer inside the text markers, or the
/// calls inside the action markers.
#[test]
fn a_json_reply_sits_inside_its_text_markers_or_the_calls_do() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let schema = json!({"type": "object", "required": ["n"], "additionalProperties": false,
                        "properties": {"n": {"type": "integer"}}});
    let reply = |single| {
        tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools()), single)
            .unwrap()
    };
    // Two calls are one array of two, inside one action block.
    let two = "<|START_ACTION|>[{\"tool_name\": \"list\", \"parameters\": {}}, {\"tool_name\": \
               \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}]<|END_ACTION|>";
    for (text, ok) in [
        ("<|START_TEXT|>{\"n\": 1}<|END_TEXT|>".to_owned(), true),
        (ACTION_BLOCK.to_owned(), true),
        (two.to_owned(), true),
        // The markers are the reply's: a bare JSON answer is not one.
        ("{\"n\": 1}".to_owned(), false),
        ("<|START_TEXT|>{\"n\": \"x\"}<|END_TEXT|>".to_owned(), false),
        ("<|START_TEXT|>{\"n\": 1}".to_owned(), false),
        ("<|START_TEXT|><|END_TEXT|>".to_owned(), false),
        // Nothing follows the end marker: the reply is over where it stands.
        ("<|START_TEXT|>{\"n\": 1}<|END_TEXT|> x".to_owned(), false),
        (format!("{ACTION_BLOCK}{ACTION_BLOCK}"), false),
    ] {
        assert_eq!(takes(&mut reply(false), &tok, &text), ok, "{text}");
    }
    for (text, ok) in [
        ("<|START_TEXT|>{\"n\": 1}<|END_TEXT|>".to_owned(), true),
        (ACTION_BLOCK.to_owned(), true),
        (two.to_owned(), false),
    ] {
        assert_eq!(takes(&mut reply(true), &tok, &text), ok, "single {text}");
    }
}

/// With no callable tool the answer is bare JSON: the prompt is primed with `<|START_TEXT|>` and
/// the grammar holds the reply to the schema alone.
#[test]
fn a_response_format_reply_without_tools_is_bare_json() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let schema =
        json!({"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}});
    let mut reply = tools_of
        .response_constraint(&tok, vocab, &eos, &schema, None, false)
        .unwrap();
    assert!(takes(&mut reply, &tok, "{\"n\": 1}"));
    let mut reply = tools_of
        .response_constraint(&tok, vocab, &eos, &schema, None, false)
        .unwrap();
    assert!(!takes(
        &mut reply,
        &tok,
        "<|START_TEXT|>{\"n\": 1}<|END_TEXT|>"
    ));
}

/// Every call the grammar lets a model write reads back as that call, whatever the tool is named
/// and however its parameters are declared, its own `$defs` and `$ref` included.
#[test]
fn what_the_grammar_takes_reads_back_as_the_call() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let long = "n".repeat(300);
    let names = [
        "f",
        "with space",
        " padded ",
        "a{b}[c]\"d",
        long.as_str(),
        "line\nbreak",
    ];
    for params in [
        json!(null),
        json!({}),
        json!({"properties": {"a": {"type": "integer"}}}),
        json!({"type": ["object", "null"]}),
        json!({"anyOf": [{"type": "object"}, {"type": "string"}]}),
        json!({
            "type": "object",
            "$defs": {"A": {"type": "integer"}},
            "properties": {"a": {"$ref": "#/$defs/A"}},
        }),
    ] {
        for name in names {
            let mut function = json!({"name": name});
            if !params.is_null() {
                function["parameters"] = params.clone();
            }
            let tools = json!([{"type": "function", "function": function}]);
            let grammar = || {
                tools_of
                    .constraint(
                        &tok,
                        vocab,
                        &eos,
                        Some(&tools),
                        Some(&ToolChoice::Required),
                        true,
                    )
                    .unwrap()
                    .expect("forced")
            };
            let written = serde_json::to_string(name).unwrap();
            for not_object in ["1", "\"s\"", "[]", "null", "true"] {
                let reply = format!(
                    "[{{\"tool_name\": {written}, \"parameters\": {not_object}}}]{ACTION_END}"
                );
                assert!(!takes(&mut grammar(), &tok, &reply), "{params}: {reply}");
            }
            let reply =
                format!("[{{\"tool_name\": {written}, \"parameters\": {{\"a\": 1}}}}]{ACTION_END}");
            assert!(takes(&mut grammar(), &tok, &reply), "{params}: {reply}");
            // The reply the primer makes of it reads back as that call, no marker in the content.
            let primed = format!("<|START_ACTION|>{reply}");
            let ids: Vec<u32> = tok
                .encode(&primed, false)
                .unwrap()
                .into_iter()
                .map(TokenId::as_u32)
                .collect();
            let mut decoded = String::new();
            crate::stream_tokens(
                &tok,
                &mut crate::StreamOffsets::default(),
                &ids,
                &mut |piece: &str| decoded.push_str(piece),
            );
            let (content, calls) =
                OutputFormat::Cohere2Moe.parse_calls(&decoded, &ToolSchemas::from_tools(&tools));
            assert_eq!(content, "", "{params}: {name:?}");
            assert_eq!(calls.len(), 1, "{params}: {name:?}");
            assert_eq!(calls[0].name, name);
            assert_eq!(calls[0].arguments, json!({"a": 1}));
        }
    }
}

/// A tool no reply could be read back as a call to is the request's fault, refused up front and
/// blamed on the tools beside a `response_format` too.
#[test]
fn a_tool_that_cannot_be_called_is_refused_naming_the_tools() {
    let (tok, vocab, eos, tools_of) = constrainer();
    for function in [
        json!({"name": ""}),
        json!({"name": "a\u{FDDC}"}),
        json!({"name": "f", "parameters": {"type": "string"}}),
        json!({"name": "f", "parameters": {"type": ["array"]}}),
        json!({"name": "f", "parameters": false}),
    ] {
        let tools = json!([{"type": "function", "function": function}]);
        let refused = tools_of
            .constraint(
                &tok,
                vocab,
                &eos,
                Some(&tools),
                Some(&ToolChoice::Required),
                false,
            )
            .err()
            .unwrap_or_else(|| panic!("{function} was taken"));
        let why = refused.downcast_ref::<GrammarRejected>();
        assert!(why.is_some_and(|r| r.in_tools), "{function}: {refused:#}");

        let schema = json!({"type": "object"});
        let refused = tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools), false)
            .err()
            .unwrap_or_else(|| panic!("{function} was taken beside a response_format"));
        let why = refused.downcast_ref::<GrammarRejected>();
        assert!(why.is_some_and(|r| r.in_tools), "{function}: {refused:#}");
    }
}
