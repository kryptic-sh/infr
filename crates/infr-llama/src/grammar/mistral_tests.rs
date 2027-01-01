//! The call grammars of a model that marks its calls with control tokens.

use super::*;
use crate::marker_tests::{marked_tokenizer, tokenizer_with};
use infr_chat::ToolSchemas;
use serde_json::json;
use tknz::TokenId;

fn marked_tokenizer_with_call_id() -> Tokenizer {
    tokenizer_with(&[
        "<s>",
        "</s>",
        "[INST]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "[CALL_ID]",
    ])
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false,
        }}},
        {"type": "function", "function": {"name": "odd \"name\"\n"}},
    ])
}

fn constrainer() -> (Tokenizer, usize, Vec<u32>, ToolConstrainer) {
    let tokenizer = marked_tokenizer();
    let vocab = tokenizer.vocab_size();
    let eos = vec![tokenizer.token_to_id("</s>").expect("eos").as_u32()];
    let format = OutputFormat::Mistral { call_id: false };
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

#[test]
fn a_forced_call_is_the_name_the_marker_and_the_arguments() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let forced = |choice| {
        tools_of
            .constraint(&tok, vocab, &eos, Some(&tools()), Some(&choice), false)
            .unwrap()
            .expect("forced")
    };
    for (reply, ok) in [
        (r#"get_weather[ARGS]{"city": "Oslo"}"#, true),
        ("odd \"name\"\n[ARGS]{}", true),
        (r#"get_weather[ARGS]{"town": "Oslo"}"#, false),
        (r#"rm_rf[ARGS]{}"#, false),
        (r#"<tool_call>"#, false),
    ] {
        let mut c = forced(ToolChoice::Required);
        assert_eq!(takes(&mut c, &tok, reply), ok, "{reply}");
    }
    let mut named = forced(ToolChoice::Function("get_weather".into()));
    assert!(!takes(&mut named, &tok, "odd \"name\"\n[ARGS]{}"));
}

#[test]
fn a_json_reply_or_calls_that_open_with_their_marker() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let schema = json!({"type": "object", "required": ["n"], "additionalProperties": false,
                        "properties": {"n": {"type": "integer"}}});
    let reply = |single| {
        tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools()), single)
            .unwrap()
    };
    let call = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Oslo"}"#;
    for (text, ok) in [
        (r#"{"n": 1}"#.to_owned(), true),
        (call.to_owned(), true),
        (format!("{call}{call}"), true),
        (r#"get_weather[ARGS]{"city": "Oslo"}"#.to_owned(), false),
    ] {
        assert_eq!(takes(&mut reply(false), &tok, &text), ok, "{text}");
    }
    for (text, ok) in [
        (r#"{"n": 1}"#.to_owned(), true),
        (call.to_owned(), true),
        (format!("{call}{call}"), false),
        (r#"get_weather[ARGS]{"city": "Oslo"}"#.to_owned(), false),
    ] {
        assert_eq!(takes(&mut reply(true), &tok, &text), ok, "single: {text}");
    }
}

#[test]
fn a_mistral_response_grammar_with_call_id_and_single_tool_call_stops_at_one_call() {
    let tok = marked_tokenizer_with_call_id();
    let vocab = tok.vocab_size();
    let eos = vec![tok.token_to_id("</s>").expect("eos").as_u32()];
    let tools_of = ToolConstrainer::for_format(OutputFormat::Mistral { call_id: true });
    let schema = json!({"type": "object", "required": ["n"], "additionalProperties": false,
                        "properties": {"n": {"type": "integer"}}});
    let call = r#"[TOOL_CALLS]get_weather[CALL_ID]abcDEF123[ARGS]{"city": "Oslo"}"#;
    let reply = |single| {
        tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools()), single)
            .unwrap()
    };
    assert!(takes(&mut reply(false), &tok, &format!("{call}{call}")));
    assert!(takes(&mut reply(true), &tok, call));
    assert!(!takes(&mut reply(true), &tok, &format!("{call}{call}")));
}

#[test]
fn a_call_id_is_nine_characters_before_the_arguments() {
    let tokenizer = marked_tokenizer_with_call_id();
    let vocab = tokenizer.vocab_size();
    let eos = vec![tokenizer.token_to_id("</s>").expect("eos").as_u32()];
    let tools_of = ToolConstrainer::for_format(OutputFormat::Mistral { call_id: true });
    for (reply, ok) in [
        (
            r#"get_weather[CALL_ID]abcDEF123[ARGS]{"city": "Oslo"}"#,
            true,
        ),
        (r#"get_weather[ARGS]{"city": "Oslo"}"#, false),
    ] {
        let mut c = tools_of
            .constraint(
                &tokenizer,
                vocab,
                &eos,
                Some(&tools()),
                Some(&ToolChoice::Required),
                false,
            )
            .unwrap()
            .expect("forced");
        assert_eq!(takes(&mut c, &tokenizer, reply), ok, "{reply}");
    }
}

/// Every call the grammar lets a model write reads back as that call, whatever the tool is named
/// and however its parameters are declared.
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
                        false,
                    )
                    .unwrap()
                    .expect("forced")
            };
            for not_object in ["1", "\"s\"", "[]", "null", "true"] {
                let reply = format!("{name}[ARGS]{not_object}");
                assert!(!takes(&mut grammar(), &tok, &reply), "{params}: {reply}");
            }
            let reply = format!("{name}[ARGS]{{\"a\": 1}}");
            assert!(takes(&mut grammar(), &tok, &reply), "{params}: {reply}");
            let marked = format!("[TOOL_CALLS]{reply}");
            let ids: Vec<u32> = tok
                .encode(&marked, false)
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
            let format = OutputFormat::Mistral { call_id: false };
            let (content, calls) = format.parse_calls(&decoded, &ToolSchemas::from_tools(&tools));
            assert_eq!(content, "", "{params}: {name:?}");
            assert_eq!(calls.len(), 1, "{params}: {name:?}");
            assert_eq!(calls[0].name, name);
            assert_eq!(calls[0].arguments, json!({"a": 1}));
        }
    }
}

/// A tool no reply could be read back as a call to is the request's fault, refused up front.
#[test]
fn a_tool_that_cannot_be_called_is_refused_naming_the_tools() {
    let (tok, vocab, eos, tools_of) = constrainer();
    for function in [
        json!({"name": ""}),
        json!({"name": "a\u{FDD0}"}),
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
    }
}

/// Parameters that only fail as an object's are the tools' fault beside a `response_format` too.
#[test]
fn parameters_that_admit_no_object_are_blamed_on_the_tools() {
    let (tok, vocab, eos, tools_of) = constrainer();
    for params in [
        json!({"enum": ["a"]}),
        json!({"anyOf": [{"type": "string"}]}),
    ] {
        let tools = json!([{"type": "function",
            "function": {"name": "f", "parameters": params}}]);
        let schema = json!({"type": "object"});
        let refused = tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools), false)
            .err()
            .unwrap_or_else(|| panic!("{params} was taken"));
        let why = refused.downcast_ref::<GrammarRejected>();
        assert!(why.is_some_and(|r| r.in_tools), "{params}: {refused:#}");
    }
}
