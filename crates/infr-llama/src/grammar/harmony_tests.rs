//! The call and answer grammars of a harmony model.

use infr_chat::{OutputFormat, ToolChoice};
use serde_json::{Value, json};
use tknz::{TokenId, Tokenizer};

use crate::grammar::{Constraint, ToolConstrainer};
use crate::marker_tests::tokenizer_with;

/// Byte-level tokenizer with Mistral and harmony markers as control tokens.
fn tokenizer() -> Tokenizer {
    tokenizer_with(&[
        "<s>",
        "</s>",
        "[INST]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[THINK]",
        "[/THINK]",
        "<|start|>",
        "<|end|>",
        "<|channel|>",
        "<|message|>",
        "<|constrain|>",
        "<|return|>",
        "<|call|>",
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
        {"type": "function", "function": {"name": "list"}},
    ])
}

fn constrainer() -> (Tokenizer, usize, Vec<u32>, ToolConstrainer) {
    let tokenizer = tokenizer();
    let vocab = tokenizer.vocab_size();
    let eos = vec![tokenizer.token_to_id("<|call|>").expect("eos").as_u32()];
    (
        tokenizer,
        vocab,
        eos,
        ToolConstrainer::for_format(OutputFormat::Harmony),
    )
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

/// The forced prompt ends `…to=functions.`, so the grammar holds the name on.
#[test]
fn a_forced_call_is_the_name_the_content_type_and_the_arguments() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let forced = |choice| {
        tools_of
            .constraint(&tok, vocab, &eos, Some(&tools()), Some(&choice), false)
            .unwrap()
            .expect("forced")
    };
    let call = "get_weather <|constrain|>json<|message|>{\"city\": \"Oslo\"}";
    for (reply, ok) in [
        (call, true),
        ("list <|constrain|>json<|message|>{}", true),
        (
            "get_weather <|constrain|>json<|message|>{\"town\": \"Oslo\"}",
            false,
        ),
        ("rm_rf <|constrain|>json<|message|>{}", false),
        ("get_weather<|message|>{\"city\": \"Oslo\"}", false),
    ] {
        let mut c = forced(ToolChoice::Required);
        assert_eq!(takes(&mut c, &tok, reply), ok, "{reply}");
    }
    let mut named = forced(ToolChoice::Function("list".into()));
    assert!(!takes(&mut named, &tok, call));
}

/// A `response_format` with callable tools: the answer in `final`, or one call regardless of
/// `single_tool_call`.
#[test]
fn a_json_reply_is_in_the_final_channel_or_one_call() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let schema = json!({"type": "object", "required": ["n"], "additionalProperties": false,
                        "properties": {"n": {"type": "integer"}}});
    let reply = |single| {
        tools_of
            .response_constraint(&tok, vocab, &eos, &schema, Some(&tools()), single)
            .unwrap()
    };
    let call = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
                {\"city\": \"Oslo\"}";
    for single in [false, true] {
        for (text, ok) in [
            ("<|channel|>final<|message|>{\"n\": 1}".to_owned(), true),
            (call.to_owned(), true),
            (format!("{call}{call}"), false),
            ("{\"n\": 1}".to_owned(), false),
            ("<|channel|>analysis<|message|>{\"n\": 1}".to_owned(), false),
        ] {
            assert_eq!(
                takes(&mut reply(single), &tok, &text),
                ok,
                "single {single}: {text}"
            );
        }
    }
}

/// A name a header cannot hold is the request's fault.
#[test]
fn a_tool_name_with_a_space_is_refused() {
    let (tok, vocab, eos, tools_of) = constrainer();
    let tools = json!([{"type": "function", "function": {"name": "two words"}}]);
    let err = tools_of
        .constraint(
            &tok,
            vocab,
            &eos,
            Some(&tools),
            Some(&ToolChoice::Required),
            false,
        )
        .err()
        .expect("refused");
    assert!(format!("{err:#}").contains("function.name"), "{err:#}");
}
