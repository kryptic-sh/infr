//! Harmony replies read from token ids, through the streaming detokenizer and the reply reader
//! together: split at every token, in one block, and at every character of the decoded text.

use infr_chat::{ChatStream, Delta, Marker, OutputFormat, ToolSchemas};
use infr_core::loader::{MetaValue, Metadata};
use tknz::{TokenId, Tokenizer};

use crate::{StreamOffsets, stream_reply};

/// The o200k markers a harmony vocabulary has, all control tokens.
const SPECIALS: [&str; 7] = [
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|message|>",
    "<|constrain|>",
    "<|return|>",
    "<|call|>",
];

/// A byte-level vocabulary of one token per byte and [`SPECIALS`].
fn vocabulary() -> Tokenizer {
    let mut chars: Vec<char> = (0u8..=255).map(tknz::byte_to_char).collect();
    chars.sort_unstable();
    let mut tokens: Vec<MetaValue> = chars
        .iter()
        .map(|c| MetaValue::Str(c.to_string()))
        .collect();
    let mut types = vec![MetaValue::I64(1); tokens.len()];
    for special in SPECIALS {
        tokens.push(MetaValue::Str(special.into()));
        types.push(MetaValue::I64(3));
    }
    let mut md = Metadata::default();
    for (key, value) in [
        ("tokenizer.ggml.model", MetaValue::Str("gpt2".into())),
        ("tokenizer.ggml.tokens", MetaValue::Arr(tokens)),
        ("tokenizer.ggml.token_type", MetaValue::Arr(types)),
        ("tokenizer.ggml.merges", MetaValue::Arr(Vec::new())),
    ] {
        md.kv.insert(key.into(), value);
    }
    crate::tokenizer::tokenizer_from_metadata(&md).expect("synthetic vocabulary")
}

#[derive(Debug, Default, PartialEq)]
struct Read {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
}

/// The reply in `pieces`, read by one stream.
fn read<'a>(pieces: impl IntoIterator<Item = &'a str>, tools: bool, single: bool) -> Read {
    let tools = tools.then(|| {
        ToolSchemas::from_tools(&serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters":
                {"type": "object", "properties": {"city": {"type": "string"}}}}}
        ]))
    });
    let mut stream = ChatStream::new(tools, true, OutputFormat::Harmony).single_call(single);
    let mut got = Read::default();
    let mut on_delta = |d| match d {
        Delta::Reasoning(t) => got.reasoning.push_str(&t),
        Delta::Content(t) => got.content.push_str(&t),
        Delta::ToolCall { name, arguments } => got.calls.push((name, arguments)),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    for piece in pieces {
        stream.push(piece, &mut on_delta);
    }
    stream.finish(&mut on_delta);
    got
}

/// The reply `text` spells, as token ids, decoded and read three ways that must agree.
fn reply(text: &str, tools: bool, single: bool) -> Read {
    let tokenizer = vocabulary();
    let ids: Vec<u32> = tokenizer
        .encode(text, false)
        .expect("encode")
        .into_iter()
        .map(TokenId::as_u32)
        .collect();
    assert!(
        SPECIALS
            .iter()
            .filter(|s| text.contains(*s))
            .all(|s| ids.contains(&tokenizer.token_to_id(s).expect("a special").as_u32())),
        "the specials of {text:?} are tokens"
    );

    let mut at = StreamOffsets::default();
    let mut pieces = Vec::new();
    for &id in &ids {
        stream_reply(&tokenizer, &mut at, &[id], None, &mut |p| {
            pieces.push(p.to_owned());
        });
    }
    let whole: String = pieces.concat();
    let by_token = read(pieces.iter().map(String::as_str), tools, single);

    let mut at = StreamOffsets::default();
    let mut block = String::new();
    stream_reply(&tokenizer, &mut at, &ids, None, &mut |p| block.push_str(p));
    assert_eq!(block, whole);
    assert_eq!(read([block.as_str()], tools, single), by_token, "{text:?}");

    for (i, _) in whole.char_indices() {
        let halves = read([&whole[..i], &whole[i..]], tools, single);
        assert_eq!(halves, by_token, "{text:?} split at {i}");
    }
    let chars = whole.chars().map(String::from).collect::<Vec<_>>();
    assert_eq!(
        read(chars.iter().map(String::as_str), tools, single),
        by_token,
        "{text:?} by character"
    );

    for part in [&by_token.reasoning, &by_token.content]
        .into_iter()
        .chain(by_token.calls.iter().flat_map(|(n, a)| [n, a]))
    {
        assert!(
            part.chars().all(|c| Marker::from_char(c).is_none())
                && SPECIALS.iter().all(|s| !part.contains(s)),
            "a marker reached the client: {part:?}"
        );
    }
    by_token
}

fn got(reasoning: &str, content: &str, calls: &[(&str, &str)]) -> Read {
    Read {
        reasoning: reasoning.into(),
        content: content.into(),
        calls: calls
            .iter()
            .map(|(n, a)| ((*n).into(), (*a).into()))
            .collect(),
    }
}

const OSLO: &[(&str, &str)] = &[("get_weather", r#"{"city":"Oslo"}"#)];

#[test]
fn the_vocabulary_reads_as_harmony() {
    let template = "<|start|>{{ role }}<|channel|>final<|message|>";
    assert_eq!(
        OutputFormat::detect(Some(template), &vocabulary()),
        OutputFormat::Harmony
    );
}

#[test]
fn analysis_is_reasoning_and_final_is_content() {
    let text = "<|channel|>analysis<|message|>I think… ✓<|end|>\
                <|start|>assistant<|channel|>final<|message|>Héllo, 世界<|return|>";
    assert_eq!(
        reply(text, true, false),
        got("I think… ✓", "Héllo, 世界", &[])
    );
}

/// The recipient named in the channel header, with and without `<|constrain|>`, and in the role.
#[test]
fn a_call_is_read_in_both_header_forms() {
    for text in [
        "<|channel|>analysis<|message|>need it<|end|><|start|>assistant<|channel|>commentary \
         to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Oslo\"}<|call|>",
        "<|channel|>analysis<|message|>need it<|end|><|start|>assistant<|channel|>commentary \
         to=functions.get_weather<|message|>{\"city\":\"Oslo\"}<|call|>",
        "<|channel|>analysis<|message|>need it<|end|><|start|>assistant \
         to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Oslo\"}<|call|>",
        "<|channel|>analysis<|message|>need it<|end|><|start|>assistant \
         to=functions.get_weather<|channel|>analysis<|constrain|>json<|message|>\
         {\"city\":\"Oslo\"}",
    ] {
        assert_eq!(reply(text, true, false), got("need it", "", OSLO), "{text}");
    }
    // A reply that begins with the recipient: the prompt ended at `assistant`.
    let text = " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Oslo\"}";
    assert_eq!(reply(text, true, false), got("", "", OSLO));
}

/// A `commentary` with no recipient is a preamble, and `<|end|>` does not end the reply.
#[test]
fn a_preamble_is_content_and_end_only_closes_a_message() {
    let text = "<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant<|channel|>\
                commentary to=functions.get_weather<|constrain|>json<|message|>\
                {\"city\":\"Oslo\"}<|call|>";
    assert_eq!(reply(text, true, false), got("", "Checking.", OSLO));
}

#[test]
fn nothing_after_return_or_call_is_read() {
    let text = "<|channel|>final<|message|>done<|return|><|start|>assistant<|channel|>final\
                <|message|>more";
    assert_eq!(reply(text, true, false), got("", "done", &[]));
    let text = "<|channel|>commentary to=functions.get_weather<|message|>{\"city\":\"Oslo\"}<|call|>\
                <|start|>assistant<|channel|>final<|message|>more";
    assert_eq!(reply(text, true, false), got("", "", OSLO));
}

/// Cut off by the length limit in every state.
#[test]
fn a_cut_reply_keeps_what_it_has() {
    let analysis = "<|channel|>analysis<|message|>hmm";
    for (cut, want) in [
        ("", got("", "", &[])),
        ("<|channel|>", got("", "", &[])),
        ("<|channel|>analys", got("", "", &[])),
        (analysis, got("hmm", "", &[])),
        (
            "<|channel|>analysis<|message|>hmm<|end|>",
            got("hmm", "", &[]),
        ),
        (
            "<|channel|>analysis<|message|>hmm<|end|><|start|>assistant<|channel|>fin",
            got("hmm", "", &[]),
        ),
        ("<|channel|>final<|message|>Par", got("", "Par", &[])),
        (
            "<|channel|>commentary to=functions.get_weather<|message|>{\"city\":\"Os",
            got("{\"city\":\"Os", "", &[]),
        ),
    ] {
        assert_eq!(reply(cut, true, false), want, "{cut:?}");
    }
}

#[test]
fn an_unknown_or_missing_channel_is_content() {
    for text in [
        "<|channel|>notes<|message|>bar<|return|>",
        "<|start|>assistant<|message|>bar<|return|>",
        "<|channel|>final <|constrain|>json<|message|>bar<|return|>",
        "bar",
    ] {
        assert_eq!(reply(text, true, false), got("", "bar", &[]), "{text:?}");
    }
}

/// The stray `commentary to=assistant` that llama.cpp's parser allows before a channel.
#[test]
fn a_stray_commentary_prefix_is_passed_over() {
    let text = "<|channel|>commentary to=assistant<|channel|>analysis<|message|>t<|end|>\
                <|start|>assistant<|channel|>commentary to=assistant<|channel|>final\
                <|message|>ok<|return|>";
    assert_eq!(reply(text, true, false), got("t", "ok", &[]));
}

#[test]
fn a_header_that_never_ends_is_content() {
    let long = "x".repeat(400);
    let text = format!("<|channel|>final {long}<|return|>");
    let want = format!("final {long}");
    assert_eq!(reply(&text, true, false), got("", &want, &[]));
}

/// A message of another role, a builtin's call and a call with no tools offered are no part of
/// the answer.
#[test]
fn what_is_no_call_and_no_answer_is_reasoning() {
    let user = "<|start|>user<|message|>hi<|end|>";
    assert_eq!(reply(user, true, false), got("hi", "", &[]));
    let builtin = "<|channel|>commentary to=python <|constrain|>code<|message|>print(1)<|call|>";
    assert_eq!(reply(builtin, true, false), got("print(1)", "", &[]));
    let call = "<|channel|>commentary to=functions.get_weather<|message|>{}<|call|>";
    assert_eq!(reply(call, false, false), got("{}", "", &[]));
}

#[test]
fn a_single_call_reply_makes_the_first_call() {
    let text = "<|channel|>commentary to=functions.get_weather<|message|>{\"city\":\"Oslo\"}\
                <|end|><|start|>assistant<|channel|>commentary to=functions.get_weather\
                <|message|>{\"city\":\"Rome\"}";
    assert_eq!(reply(text, true, true), got("", "", OSLO));
    assert_eq!(reply(text, true, false).calls.len(), 2);
}
