//! A Cohere2MoE request that needs a call grammar is refused: this build has no grammar for the
//! format, so nothing is constrained to another format's shape.

use super::*;
use crate::marker_tests::cohere_tokenizer;
use serde_json::json;

#[test]
fn a_cohere2moe_request_that_needs_a_call_grammar_is_refused() {
    let tokenizer = cohere_tokenizer();
    let vocab = tokenizer.vocab_size();
    let eos = vec![tokenizer.token_to_id("</s>").expect("eos").as_u32()];
    let constrainer = ToolConstrainer::for_format(OutputFormat::Cohere2Moe);
    let tools = json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}
        }}}
    ]);

    let Err(refused) = constrainer.constraint(
        &tokenizer,
        vocab,
        &eos,
        Some(&tools),
        Some(&ToolChoice::Required),
    ) else {
        panic!("no grammar for the format");
    };
    let refused = refused
        .downcast_ref::<GrammarRejected>()
        .expect("a grammar refusal");
    // Neither refusal blames the request's valid `tools`: the format has no grammar.
    assert!(!refused.in_tools, "{refused:?}");
    assert!(refused.message.contains("tool-call grammar"), "{refused:?}");

    let schema = json!({"type": "object", "required": ["n"],
                        "properties": {"n": {"type": "integer"}}});
    for tools in [Some(&tools), None] {
        let Err(refused) =
            constrainer.response_constraint(&tokenizer, vocab, &eos, &schema, tools, false)
        else {
            panic!("no grammar for the format");
        };
        let refused = refused
            .downcast_ref::<GrammarRejected>()
            .expect("a grammar refusal");
        // A `response_format` reply is blamed on `response_format`, not on its `tools`.
        assert!(!refused.in_tools, "{refused:?}");
        assert!(refused.message.contains("tool-call grammar"), "{refused:?}");
    }
}
