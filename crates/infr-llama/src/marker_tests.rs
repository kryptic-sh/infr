//! Marker tokens through the stream, from token ids to chat deltas.

use super::*;
use infr_chat::{ChatStream, Delta, Marker, OutputFormat, ToolSchemas};
use infr_core::MetaValue;
use tknz::{TokenId, Tokenizer};

/// The control tokens of [`marked_tokenizer`], a few of them markers.
const CONTROL: [&str; 7] = [
    "<s>",
    "</s>",
    "[INST]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[THINK]",
    "[/THINK]",
];

/// A byte-level vocabulary, one token per byte, plus `control` as CONTROL tokens, built by the
/// loader as a GGUF's is.
pub fn tokenizer_with(control: &[&str]) -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255)
        .map(|b| tknz::byte_to_char(b).to_string())
        .collect();
    tokens.sort_unstable();
    let mut types = vec![MetaValue::U64(1); tokens.len()];
    for t in control {
        tokens.push((*t).to_owned());
        types.push(MetaValue::U64(3));
    }
    let mut md = infr_core::Metadata::default();
    for (k, v) in [
        ("tokenizer.ggml.model", MetaValue::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens",
            MetaValue::Arr(tokens.into_iter().map(MetaValue::Str).collect()),
        ),
        ("tokenizer.ggml.token_type", MetaValue::Arr(types)),
        ("tokenizer.ggml.merges", MetaValue::Arr(Vec::new())),
    ] {
        md.kv.insert(k.into(), v);
    }
    crate::tokenizer::tokenizer_from_metadata(&md).expect("synthetic vocab")
}

/// A vocabulary with Mistral's markers.
pub fn marked_tokenizer() -> Tokenizer {
    tokenizer_with(&CONTROL)
}

/// The ids of `text`, its control-token spellings as their tokens.
fn ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text, false)
        .unwrap()
        .into_iter()
        .map(TokenId::as_u32)
        .collect()
}

/// The pieces `ids` stream as, a token at a time.
fn pieces(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
    let mut out = Vec::new();
    let mut at = StreamOffsets::default();
    for &id in ids {
        stream_token(tok, &mut at, id, &mut |p: &str| out.push(p.to_owned()));
    }
    out
}

/// What a reply of `ids` gives a client offering `get_weather`: reasoning, content and calls,
/// read in `format`.
fn reply(
    tok: &Tokenizer,
    ids: &[u32],
    format: OutputFormat,
) -> (String, String, Vec<(String, String)>) {
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "get_weather"}}
    ]));
    let mut stream = ChatStream::new(Some(tools), true, format);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::Content(t) => content.push_str(&t),
        Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    for p in pieces(tok, ids) {
        stream.push(&p, &mut on_delta);
    }
    stream.finish(&mut on_delta);
    (reasoning, content, calls)
}

#[test]
fn marker_tokens_are_kept_and_other_control_tokens_are_not() {
    let tok = marked_tokenizer();
    let stream = pieces(&tok, &ids(&tok, "<s>a[INST]b[THINK]c[/THINK]d</s>")).concat();
    assert_eq!(
        stream,
        format!(
            "ab{}c{}d",
            Marker::Think.as_char(),
            Marker::ThinkEnd.as_char()
        )
    );
}

#[test]
fn reasoning_and_parallel_calls_are_read_from_their_tokens() {
    let tok = marked_tokenizer();
    let reply_ids = ids(
        &tok,
        "[THINK]two cities[/THINK]Looking.\
         [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"}\
         [TOOL_CALLS]get_weather[ARGS]{\"city\": \"a{\\\"}b\"}</s>",
    );
    let (reasoning, content, calls) =
        reply(&tok, &reply_ids, OutputFormat::Mistral { call_id: false });
    assert_eq!(reasoning, "two cities");
    assert_eq!(content, "Looking.");
    let call = |args: &str| ("get_weather".to_owned(), args.to_owned());
    assert_eq!(
        calls,
        [call(r#"{"city":"Oslo"}"#), call(r#"{"city":"a{\"}b"}"#)]
    );
}

/// A marker's spelling written as ordinary tokens is text, and a marker character spelled out
/// byte by byte never reaches the stream, whether the vocabulary keeps markers or not.
#[test]
fn a_marker_written_as_text_is_not_a_marker() {
    let plain = tokenizer_with(&["</s>"]);
    for tok in [marked_tokenizer(), plain] {
        // Byte tokens only, which every vocabulary here numbers alike: what a model quoting the
        // marker back writes.
        let ids = ids(&tokenizer_with(&[]), "[TOOL_CALLS] \u{FDD0}f\u{FDD1}{}");
        let stream = pieces(&tok, &ids);
        assert!(
            stream
                .iter()
                .all(|p| p.chars().all(|c| Marker::from_char(c).is_none())),
            "{stream:?}"
        );
        let (_, content, calls) = reply(&tok, &ids, OutputFormat::Mistral { call_id: false });
        assert_eq!(content, "[TOOL_CALLS] f{}");
        assert!(calls.is_empty(), "{calls:?}");
    }
}

/// A vocabulary without `[ARGS]` keeps none: its control tokens stay out of the stream.
#[test]
fn a_vocabulary_without_args_keeps_no_marker() {
    let tok = tokenizer_with(&["[TOOL_CALLS]", "[THINK]"]);
    assert_eq!(
        pieces(&tok, &ids(&tok, "a[TOOL_CALLS][THINK]b")).concat(),
        "ab"
    );
}

/// A marker between the bytes of one character breaks the character, not the marker or the text
/// after it.
#[test]
fn a_marker_between_the_bytes_of_a_character_is_still_a_marker() {
    let tok = marked_tokenizer();
    let bytes = ids(&tokenizer_with(&[]), "\u{e9}");
    assert_eq!(bytes.len(), 2);
    let mut reply_ids = vec![bytes[0]];
    reply_ids.extend(ids(&tok, "[THINK]"));
    reply_ids.push(bytes[1]);
    reply_ids.extend(ids(&tok, "hm[/THINK]ok"));
    let (reasoning, content, calls) =
        reply(&tok, &reply_ids, OutputFormat::Mistral { call_id: false });
    assert_eq!(reasoning, "\u{FFFD}hm");
    assert_eq!(content, "\u{FFFD}ok");
    assert!(calls.is_empty(), "{calls:?}");
}

/// The format is the override template's where there is one, else the file's own.
#[test]
fn the_output_format_is_read_from_the_template_in_use() {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    let mistral = "[TOOL_CALLS][ARGS]";
    let other = "<tool_call>";
    let mistral_format = OutputFormat::Mistral { call_id: false };
    let tokens: Vec<String> = (0u8..=255)
        .map(|b| tknz::byte_to_char(b).to_string())
        .chain(CONTROL.map(str::to_owned))
        .collect();
    let mut types = vec![1; tokens.len() - CONTROL.len()];
    types.resize(tokens.len(), 3);
    let gguf = |template: &str| {
        let model = SyntheticModel {
            meta: vec![
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens.clone())),
                (
                    "tokenizer.ggml.token_type".into(),
                    Meta::I32Arr(types.clone()),
                ),
                ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
                ("tokenizer.chat_template".into(), Meta::Str(template.into())),
            ],
            tensors: Vec::new(),
        };
        TempGguf::write("output-format", &model)
    };
    let file = |template: &str, name: &str| {
        let path = std::env::temp_dir().join(format!("infr-format-{name}-{}", std::process::id()));
        std::fs::write(&path, template).expect("write the template");
        path
    };
    let (mistral_file, other_file) = (file(mistral, "mistral"), file(other, "other"));
    for (embedded, template_file, want) in [
        (mistral, None, mistral_format),
        (other, None, OutputFormat::Tagged),
        (other, Some(&mistral_file), mistral_format),
        (mistral, Some(&other_file), OutputFormat::Tagged),
    ] {
        let mut cfg = crate::EngineConfig::default();
        cfg.chat.template_file = template_file.cloned();
        let got = crate::chat::output_format_of(gguf(embedded).path(), None, &cfg).unwrap();
        assert_eq!(got, want, "{embedded} with {template_file:?}");
    }
    for path in [mistral_file, other_file] {
        std::fs::remove_file(path).expect("remove the template");
    }
}

/// The control tokens of a Cohere2MoE vocabulary (North Code), its six markers among them.
const COHERE_CONTROL: [&str; 10] = [
    "<s>",
    "</s>",
    "<|START_OF_TURN_TOKEN|>",
    "<|CHATBOT_TOKEN|>",
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
];

/// A vocabulary with Cohere2MoE's markers.
pub fn cohere_tokenizer() -> Tokenizer {
    tokenizer_with(&COHERE_CONTROL)
}

/// Kept though they are control tokens, each of Cohere2MoE's six markers streams as its
/// noncharacter.
#[test]
fn cohere_marker_tokens_are_kept_as_their_noncharacters() {
    let tok = cohere_tokenizer();
    let stream = pieces(
        &tok,
        &ids(
            &tok,
            "a<|START_THINKING|>b<|END_THINKING|>c<|START_TEXT|>d<|END_TEXT|>\
             e<|START_ACTION|>f<|END_ACTION|>g",
        ),
    )
    .concat();
    assert_eq!(
        stream,
        "a\u{FDDC}b\u{FDDD}c\u{FDDE}d\u{FDDF}e\u{FDE0}f\u{FDE1}g"
    );
}

/// A Cohere2MoE reply's reasoning, text and calls are read from its tokens.
#[test]
fn cohere_reasoning_text_and_calls_are_read_from_their_tokens() {
    let tok = cohere_tokenizer();
    let call = |city: &str| ("get_weather".to_owned(), format!(r#"{{"city":"{city}"}}"#));
    let reply_ids = ids(
        &tok,
        "<|START_THINKING|>two cities<|END_THINKING|>\
         <|START_TEXT|>Looking.<|END_TEXT|>\
         <|START_ACTION|>[{\"tool_call_id\": 0, \"tool_name\": \"get_weather\", \
         \"parameters\": {\"city\": \"Oslo\"}}]<|END_ACTION|></s>",
    );
    let (reasoning, content, calls) = reply(&tok, &reply_ids, OutputFormat::Cohere2Moe);
    assert_eq!(reasoning, "two cities");
    assert_eq!(content, "Looking.");
    assert_eq!(calls, [call("Oslo")]);

    // The reasoning runs into the action block with no end marker of its own.
    let reply_ids = ids(
        &tok,
        "<|START_THINKING|>one call<|START_ACTION|>[{\"tool_name\": \"get_weather\", \
         \"parameters\": {\"city\": \"Bergen\"}}]<|END_ACTION|></s>",
    );
    let (reasoning, content, calls) = reply(&tok, &reply_ids, OutputFormat::Cohere2Moe);
    assert_eq!(reasoning, "one call");
    assert_eq!(content, "");
    assert_eq!(calls, [call("Bergen")]);
}
