use super::*;
use tknz::{BpeConfig, BpeModel, TokenKind, Vocab};

fn vocabulary(special: &[&str]) -> Tokenizer {
    let mut vb = Vocab::builder();
    for &t in special {
        vb.add_token(t, TokenKind::Control, None).unwrap();
    }
    let vocab = vb.build().unwrap();
    let model = BpeModel::without_merges(vocab, BpeConfig::default()).unwrap();
    Tokenizer::builder(model).build().unwrap()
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

/// The Cohere2MoE format needs both the template's blocks and the vocabulary's markers.
#[test]
fn cohere_needs_the_template_and_the_vocabulary() {
    let template = "<|START_TEXT|>…<|START_ACTION|>";
    let cohere = vocabulary(&[
        "<|START_THINKING|>",
        "<|END_THINKING|>",
        "<|START_TEXT|>",
        "<|END_TEXT|>",
        "<|START_ACTION|>",
        "<|END_ACTION|>",
    ]);
    let mistral = vocabulary(&["[TOOL_CALLS]", "[ARGS]"]);
    let harmony = vocabulary(&["<|start|>", "<|channel|>", "<|message|>"]);
    let detect =
        |template: &str, tokenizer: &Tokenizer| OutputFormat::detect(Some(template), tokenizer);
    assert_eq!(detect(template, &cohere), OutputFormat::Cohere2Moe);
    // The template without the markers, and the markers without the template, keep nothing.
    assert_eq!(detect(template, &mistral), OutputFormat::Tagged);
    assert_eq!(detect(template, &harmony), OutputFormat::Tagged);
    assert_eq!(detect("<|START_TEXT|>…", &cohere), OutputFormat::Tagged);
    assert_eq!(detect("<|START_ACTION|>…", &cohere), OutputFormat::Tagged);
    // Another format's template keeps its own reading, which a Cohere vocabulary does not make.
    assert_eq!(
        detect("'[TOOL_CALLS]' + name + '[ARGS]' + arguments", &cohere),
        OutputFormat::Tagged
    );
    assert_eq!(
        detect("<|start|> <|channel|> <|message|>", &cohere),
        OutputFormat::Tagged
    );
}

/// Only a template that writes some marked format's blocks is one worth loading a vocabulary for.
#[test]
fn template_may_be_marked_tells_the_marked_templates() {
    for template in [
        "'[TOOL_CALLS]' + name + '[ARGS]' + arguments",
        "<|start|> <|channel|> <|message|>",
        "<|START_TEXT|>…<|START_ACTION|>",
    ] {
        assert!(OutputFormat::template_may_be_marked(template), "{template}");
    }
    for template in ["<tool_call>", "<|START_TEXT|>", "<|START_ACTION|>"] {
        assert!(
            !OutputFormat::template_may_be_marked(template),
            "{template}"
        );
    }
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
