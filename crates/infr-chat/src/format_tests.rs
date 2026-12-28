use super::*;
use tokenizers::AddedToken;
use tokenizers::models::bpe::BPE;

fn vocabulary(special: &[&str]) -> Tokenizer {
    let mut tokenizer = Tokenizer::new(BPE::default());
    let tokens: Vec<_> = special
        .iter()
        .map(|t| AddedToken::from((*t).to_owned(), true))
        .collect();
    tokenizer.add_special_tokens(&tokens);
    tokenizer
}

#[test]
fn the_format_needs_the_template_and_the_vocabulary() {
    let marked = vocabulary(&["[TOOL_CALLS]", "[ARGS]"]);
    let with_ids = vocabulary(&["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"]);
    let plain = vocabulary(&["[TOOL_CALLS]"]);
    let ministral = "'[TOOL_CALLS]' + name + '[ARGS]' + arguments";
    let small = "'[TOOL_CALLS]' + name + '[CALL_ID]' + id + '[ARGS]'";
    assert_eq!(
        OutputFormat::detect(Some(ministral), &marked),
        OutputFormat::Mistral { call_id: false }
    );
    assert_eq!(
        OutputFormat::detect(Some(small), &with_ids),
        OutputFormat::Mistral { call_id: true }
    );
    for (template, tokenizer) in [
        (Some(ministral), &plain),
        (Some("'[TOOL_CALLS]' + calls|tojson"), &marked),
        (Some("<tool_call>"), &marked),
        (None, &marked),
    ] {
        assert_eq!(
            OutputFormat::detect(template, tokenizer),
            OutputFormat::Tagged
        );
    }
}

#[test]
fn harmony_needs_the_template_and_the_vocabulary() {
    let template = "<|start|> <|channel|> <|message|>";
    let harmony = vocabulary(&["<|start|>", "<|channel|>", "<|message|>"]);
    let other = vocabulary(&["[TOOL_CALLS]", "[ARGS]"]);
    let detect = |tokenizer| OutputFormat::detect(Some(template), tokenizer);
    assert_eq!(detect(&harmony), OutputFormat::Harmony);
    assert_eq!(detect(&other), OutputFormat::Tagged);
}

/// `[CALL_ID]` is written only where the vocabulary has the token too.
#[test]
fn a_call_id_needs_the_token_as_well_as_the_template() {
    let template = "'[TOOL_CALLS]' '[CALL_ID]' '[ARGS]'";
    for (tokens, call_id) in [
        (&["[TOOL_CALLS]", "[ARGS]"][..], false),
        (&["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"][..], true),
    ] {
        assert_eq!(
            OutputFormat::detect(Some(template), &vocabulary(tokens)),
            OutputFormat::Mistral { call_id }
        );
    }
}
