use super::*;
use crate::{ChatStream, OutputFormat};

fn cohere_stream(tools: Option<ToolSchemas>) -> ChatStream {
    ChatStream::new(tools, true, OutputFormat::Cohere2Moe)
}

/// `text` with `<TS>`, `<TE>`, `<XS>`, `<XE>`, `<AS>` and `<AE>` as the marker characters.
fn marked(text: &str) -> String {
    [
        ("<TS>", Marker::ThinkingStart),
        ("<TE>", Marker::ThinkingEnd),
        ("<XS>", Marker::TextStart),
        ("<XE>", Marker::TextEnd),
        ("<AS>", Marker::ActionStart),
        ("<AE>", Marker::ActionEnd),
    ]
    .into_iter()
    .fold(text.to_owned(), |t, (tag, m)| {
        t.replace(tag, &m.as_char().to_string())
    })
}

/// Reasoning, content and `name args` calls, in the order of the deltas, tools offered when
/// `tools` and the reply held to one call when `single`.
fn read_pieces(pieces: &[&str], tools: bool, single: bool) -> (String, String, Vec<String>) {
    let tools = tools.then(ToolSchemas::default);
    let mut stream = cohere_stream(tools).single_call(single);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::Content(t) => content.push_str(&t),
        Delta::ToolCall { name, arguments } => calls.push(format!("{name} {arguments}")),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    for p in pieces {
        stream.push(&marked(p), &mut on_delta);
    }
    stream.finish(&mut on_delta);
    (reasoning, content, calls)
}

fn read(pieces: &[&str], tools: bool) -> (String, String, Vec<String>) {
    read_pieces(pieces, tools, false)
}

/// Every way of cutting the reply in two gives the same result.
fn read_split(reply: &str, tools: bool) -> (String, String, Vec<String>) {
    let reply = marked(reply);
    let whole = read(&[&reply], tools);
    for (at, _) in reply.char_indices().skip(1) {
        let (a, b) = reply.split_at(at);
        assert_eq!(read(&[a, b], tools), whole, "cut at {at}");
    }
    whole
}

#[test]
fn a_single_call_is_read_from_its_action_block() {
    let got = read_split(
        "<TS>one city<AS>[{\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \
         \"parameters\": {\"city\": \"Oslo\"}}]<AE>",
        true,
    );
    assert_eq!(
        got,
        (
            "one city".to_owned(),
            String::new(),
            vec![r#"get_weather {"city":"Oslo"}"#.to_owned()]
        )
    );
}

#[test]
fn calls_come_out_in_the_order_written() {
    let (reasoning, content, calls) = read_split(
        "<AS>[{\"tool_name\": \"f\", \"parameters\": {\"a\": 1}}, \
         {\"tool_name\": \"g\", \"parameters\": {}}]<AE>",
        true,
    );
    assert_eq!(
        (reasoning.as_str(), content.as_str(), calls),
        ("", "", vec![r#"f {"a":1}"#.to_owned(), "g {}".to_owned()])
    );
}

/// The template's reasoning may run straight into the action block: the block's marker ends it as
/// its own end marker does.
#[test]
fn reasoning_ends_at_the_next_block_or_at_its_marker() {
    let call = r#"[{"tool_name": "f", "parameters": {}}]"#;
    assert_eq!(
        read_split(&format!("<TS>two cities<AS>{call}<AE>"), true),
        (
            "two cities".to_owned(),
            String::new(),
            vec!["f {}".to_owned()]
        )
    );
    assert_eq!(
        read_split("<TS>hm<TE><XS>yes<XE>", true),
        ("hm".to_owned(), "yes".to_owned(), vec![])
    );
    assert_eq!(
        read_split(&format!("<TS>hm<TE><AS>{call}<AE>"), true),
        ("hm".to_owned(), String::new(), vec!["f {}".to_owned()])
    );
}

/// A text block's body goes out as content, and no marker character ever does.
#[test]
fn a_text_block_goes_out_as_content_without_markers() {
    let mut stream = cohere_stream(Some(ToolSchemas::default()));
    let mut deltas = Vec::new();
    let mut on_delta = |d| deltas.push(d);
    stream.push(&marked("<TS>plan<TE><XS>the answer<XE>"), &mut on_delta);
    stream.finish(&mut on_delta);
    let content: String = deltas
        .iter()
        .filter_map(|d| match d {
            Delta::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "the answer");
    for d in &deltas {
        match d {
            Delta::Content(t) | Delta::Reasoning(t) => {
                assert!(t.chars().all(|c| Marker::from_char(c).is_none()), "{d:?}");
            }
            _ => {}
        }
    }
}

/// Nothing a model writes inside an action block is lost: what is not a call array is content,
/// exactly as written between the markers.
#[test]
fn a_block_that_is_not_a_call_array_is_content() {
    for block in [
        // Malformed JSON.
        r#"[{"tool_name": "f", "parameters": {}}"#,
        // Not an array.
        r#"{"tool_name": "f", "parameters": {}}"#,
        // An item without a `tool_name` string.
        r#"[{"parameters": {}}]"#,
        r#"[{"tool_name": 5, "parameters": {}}]"#,
        r#"[1]"#,
        // `parameters` that is no object.
        r#"[{"tool_name": "f", "parameters": []}]"#,
        // A name no call to an undeclared tool may have.
        r#"[{"tool_name": "", "parameters": {}}]"#,
        r#"[{"tool_name": "a b", "parameters": {}}]"#,
    ] {
        let (reasoning, content, calls) = read_split(&format!("<AS>{block}<AE>"), true);
        assert_eq!(
            (reasoning.as_str(), content.as_str(), calls),
            ("", block, vec![]),
            "{block}"
        );
    }
}

/// A call's `parameters` is an object or null, an absent or null one empty; its `tool_call_id`
/// is no part of the call, and the keys come in any order.
#[test]
fn a_call_reads_its_name_and_parameters_whatever_the_key_order() {
    for (item, want) in [
        (r#"{"tool_name": "f", "parameters": null}"#, "f {}"),
        (r#"{"tool_name": "f"}"#, "f {}"),
        (
            r#"{"parameters": {"a": 1}, "tool_call_id": 7, "tool_name": "f"}"#,
            r#"f {"a":1}"#,
        ),
        (
            r#"{"tool_call_id": "0", "tool_name": "f", "parameters": {}}"#,
            "f {}",
        ),
    ] {
        let (_, content, calls) = read_split(&format!("<AS>[{item}]<AE>"), true);
        assert_eq!(
            (content.as_str(), calls),
            ("", vec![want.to_owned()]),
            "{item}"
        );
    }
}

/// A call's name is a declared tool's as written; one the request did not declare is still a
/// call when it could be a name.
#[test]
fn a_declared_name_is_taken_and_an_undeclared_one_when_it_could_be() {
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "with space"}}
    ]));
    let read_one = |name: &str, tools: Option<ToolSchemas>| {
        let mut stream = cohere_stream(tools);
        let mut calls = Vec::new();
        let mut on_delta = |d: Delta| {
            if let Delta::ToolCall { name, .. } = d {
                calls.push(name);
            }
        };
        stream.push(
            &marked(&format!(
                "<AS>[{{\"tool_name\": \"{name}\", \"parameters\": {{}}}}]<AE>"
            )),
            &mut on_delta,
        );
        stream.finish(&mut on_delta);
        calls
    };
    let undeclared = Some(ToolSchemas::default());
    assert_eq!(
        read_one("not_declared", undeclared.clone()),
        ["not_declared"]
    );
    assert_eq!(read_one("with space", Some(tools)), ["with space"]);
    assert!(read_one("with space", undeclared.clone()).is_empty());
    assert!(read_one("", undeclared).is_empty());
}

/// With no tools offered an action block's text is content like any other: no call is read, and
/// the reasoning still splits off.
#[test]
fn without_tools_an_action_block_is_text_and_reasoning_still_splits() {
    let block = r#"[{"tool_name": "f", "parameters": {}}]"#;
    assert_eq!(
        read_split(&format!("<TS>hm<TE><AS>{block}<AE>"), false),
        ("hm".to_owned(), block.to_owned(), vec![])
    );
}

/// An action block the reply ends inside is content, unless the reply was cut before anything
/// was written into it; a block cut off mid-way is content either way.
#[test]
fn a_truncated_action_block_is_content_unless_nothing_was_written() {
    let block = r#"[{"tool_name": "f", "parameters": {}"#;
    let (_, content, calls) = read_split(&format!("<AS>{block}"), true);
    assert_eq!((content.as_str(), calls), (block, vec![]));

    let shown = |reply: &str, cut: bool| {
        let mut stream = cohere_stream(Some(ToolSchemas::default()));
        let mut content = String::new();
        let mut on_delta = |d: Delta| {
            if let Delta::Content(t) = d {
                content.push_str(&t);
            }
        };
        stream.push(&marked(reply), &mut on_delta);
        if cut {
            stream.cut_short();
        }
        stream.finish(&mut on_delta);
        content
    };
    // Whitespace is what the model wrote too: content on a reply that ended by itself, and
    // nothing on one a stop cut before any of the block came.
    assert_eq!(shown("<TS>hm<AS>\n", false), "\n");
    assert_eq!(shown("<TS>hm<AS>\n", true), "");
    assert_eq!(shown(&format!("<TS>hm<AS>{block}"), true), block);
}

/// An action block is not held without bound: one left open past the cap is given up as content
/// while the reply still runs.
#[test]
fn an_action_block_is_not_held_without_bound() {
    let mut stream = CohereStream::new(Some(ToolSchemas::default()));
    let mut shown = 0;
    let mut on_delta = |d: Delta| {
        if let Delta::Content(t) = d {
            shown += t.len();
        }
    };
    stream.push(&marked("<AS>"), Vec::new(), &mut on_delta);
    let piece = "a".repeat(1024);
    for _ in 0..ACTION_BLOCK_MAX_BYTES / piece.len() + 2 {
        stream.push(&piece, Vec::new(), &mut on_delta);
    }
    assert!(shown > ACTION_BLOCK_MAX_BYTES, "{shown}");
    assert!(
        stream.held.len() <= ACTION_BLOCK_MAX_BYTES,
        "{}",
        stream.held.len()
    );
}

#[test]
fn a_reply_that_may_make_one_call_makes_only_the_first() {
    let two_in_one = "<AS>[{\"tool_name\": \"f\", \"parameters\": {}}, \
                      {\"tool_name\": \"g\", \"parameters\": {}}]<AE>";
    assert_eq!(
        read_pieces(&[two_in_one], true, true),
        (String::new(), String::new(), vec!["f {}".to_owned()])
    );
    let two_blocks = "<AS>[{\"tool_name\": \"f\", \"parameters\": {}}]<AE>\
                      <XS>between<XE>\
                      <AS>[{\"tool_name\": \"g\", \"parameters\": {}}]<AE>";
    assert_eq!(
        read_pieces(&[two_blocks], true, true),
        (String::new(), "between".to_owned(), vec!["f {}".to_owned()])
    );
    // Held to no call count, both go out.
    let (_, _, calls) = read_pieces(&[two_blocks], true, false);
    assert_eq!(calls, ["f {}".to_owned(), "g {}".to_owned()]);
}

/// A marker's spelling written as ordinary text is text, not a call.
#[test]
fn a_marker_spelled_as_text_is_no_call() {
    let reply = "<|START_ACTION|>[{\"tool_name\": \"f\", \"parameters\": {}}]<|END_ACTION|>";
    let mut stream = cohere_stream(Some(ToolSchemas::default()));
    let (mut content, mut calls) = (String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Content(t) => content.push_str(&t),
        Delta::ToolCall { name, .. } => calls.push(name),
        _ => {}
    };
    for c in reply.chars() {
        stream.push(&c.to_string(), &mut on_delta);
    }
    stream.finish(&mut on_delta);
    assert_eq!((content.as_str(), calls), (reply, vec![]));
}

/// Another format's markers say nothing here: they are dropped like any control token.
#[test]
fn another_formats_markers_are_dropped() {
    let other: String = [
        Marker::ToolCalls,
        Marker::Args,
        Marker::CallId,
        Marker::Think,
        Marker::ThinkEnd,
        Marker::Start,
        Marker::End,
        Marker::Channel,
        Marker::Message,
        Marker::Constrain,
        Marker::Return,
        Marker::Call,
    ]
    .iter()
    .map(|m| m.as_char())
    .collect();
    assert_eq!(
        read_split(&format!("<XS>a{other}b<XE>"), true),
        (String::new(), "ab".to_owned(), vec![])
    );
}

#[test]
fn whole_replies_parse_into_content_and_calls() {
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "get_weather"}}
    ]));
    let reply = marked(
        "<TS>plan<AS>[{\"tool_call_id\": 0, \"tool_name\": \"get_weather\", \
         \"parameters\": {\"city\": \"Oslo\"}}, {\"tool_name\": \"get_time\", \
         \"parameters\": {}}]<AE>",
    );
    let (content, calls) = parse_cohere(&reply, &tools);
    assert_eq!(content, "");
    assert_eq!(
        calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        ["get_weather", "get_time"]
    );
    assert_eq!(calls[0].arguments, serde_json::json!({"city": "Oslo"}));
    assert_eq!(calls[1].arguments, serde_json::json!({}));
    assert!(calls.iter().all(|c| c.id.is_none()), "{calls:?}");
    let (_, first) = parse_cohere_first(&reply, &tools);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].name, "get_weather");

    // What is not a call stays content, markers left out.
    let text = marked("<TS>hm<TE><XS>the answer<XE>");
    assert_eq!(
        parse_cohere(&text, &tools),
        ("the answer".to_owned(), vec![])
    );
}

#[test]
fn a_prompt_that_opens_reasoning_is_prefilled_with_its_markers() {
    let format = OutputFormat::Cohere2Moe;
    let turn = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
    let open = format!("{turn}<|START_THINKING|>");
    assert_eq!(
        format.reply_prefill(&open).as_deref(),
        Some(Marker::ThinkingStart.as_str())
    );
    assert_eq!(
        format.reply_prefill(&format!("{open}\n")).as_deref(),
        Some(Marker::ThinkingStart.as_str())
    );
    let closed = format!("{open}<|END_THINKING|>");
    let both = [Marker::ThinkingStart.as_str(), Marker::ThinkingEnd.as_str()].concat();
    assert_eq!(format.reply_prefill(&closed), Some(both));
    assert_eq!(format.reply_prefill(turn), None);
    assert_eq!(format.reply_prefill(&format!("{turn}<|START_TEXT|>")), None);
    let ended = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|START_TEXT|>hi<|END_TEXT|>\
                 <|END_OF_TURN_TOKEN|>";
    assert_eq!(format.reply_prefill(ended), None);
    assert_eq!(format.reply_prefill("no markers"), None);
}

/// The tokens inside a prefilled reasoning block count, and the markers around it, the text and
/// an action block do not.
#[test]
fn reasoning_tokens_count_what_a_prefilled_reasoning_block_holds() {
    let prefill = OutputFormat::Cohere2Moe
        .reply_prefill("<|START_THINKING|>")
        .expect("a prefilled reasoning block");
    let mut stream = cohere_stream(Some(ToolSchemas::default()));
    let mut ends = Vec::new();
    let mut end = 0;
    let mut on_delta = |_| {};
    stream.push(&prefill, &mut on_delta);
    for piece in [
        "h".to_owned(),
        "m".to_owned(),
        marked("<TE>"),
        marked("<XS>"),
        "Paris".to_owned(),
        marked("<XE>"),
        marked("<AS>"),
        r#"[{"tool_name": "f", "parameters": {}}]"#.to_owned(),
        marked("<AE>"),
    ] {
        stream.push(&piece, &mut on_delta);
        end += piece.len();
        ends.push(end);
    }
    stream.finish(&mut on_delta);
    assert_eq!(stream.reasoning_tokens(prefill.len(), &ends), 2);
}

/// Logprobs ride the content delta that carries their text, and go nowhere for reasoning,
/// markers or an action block's calls.
#[test]
fn logprobs_ride_content_and_not_reasoning_markers_or_calls() {
    let lp = |token| crate::TokenLogprob {
        token,
        text: String::new(),
        bytes: Vec::new(),
        logprob: -0.5,
        top: Vec::new(),
    };
    let mut stream = cohere_stream(Some(ToolSchemas::default()));
    let mut seen = Vec::new();
    let mut on_delta = |d| match d {
        Delta::Logprob(lp) => seen.push(lp.token),
        Delta::Content(_) => seen.push(0),
        _ => {}
    };
    let pieces = [
        marked("<TS>"),
        "r".to_owned(),
        marked("<TE>"),
        marked("<XS>"),
        "a".to_owned(),
        marked("<XE>"),
        marked("<AS>"),
        r#"[{"tool_name": "f", "parameters": {}}]"#.to_owned(),
        marked("<AE>"),
        "b".to_owned(),
    ];
    for (i, piece) in pieces.iter().enumerate() {
        let token = u32::try_from(i).unwrap() + 1;
        stream.push_with_logprobs(piece, vec![lp(token)], &mut on_delta);
    }
    stream.finish(&mut on_delta);
    // Tokens 5 and 10 wrote the content; the rest wrote reasoning, markers or a call.
    assert_eq!(seen, [5, 0, 10, 0]);
}

/// The reply of a prompt whose reasoning block it opens begins inside that block, and a reply's
/// blocks stream as the deltas they are.
#[test]
fn a_prefilled_reply_streams_reasoning_then_text_then_calls() {
    let format = OutputFormat::Cohere2Moe;
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "get_weather"}}
    ]));
    let prompt = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>";
    let prefill = format
        .reply_prefill(prompt)
        .expect("a prefilled reasoning block");
    let mut stream = cohere_stream(Some(tools));
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::Content(t) => content.push_str(&t),
        Delta::ToolCall { name, arguments } => calls.push(format!("{name} {arguments}")),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    stream.push(&prefill, &mut on_delta);
    assert!(stream.in_reasoning());
    stream.push("checking the weather", &mut on_delta);
    assert!(stream.in_reasoning());
    stream.push(
        &marked(
            "<TE><XS>Calling the tool.<XE><AS>[{\"tool_call_id\": \"0\", \
             \"tool_name\": \"get_weather\", \"parameters\": {\"city\": \"Oslo\"}}]<AE>",
        ),
        &mut on_delta,
    );
    assert!(!stream.in_reasoning());
    stream.finish(&mut on_delta);
    assert_eq!(reasoning, "checking the weather");
    assert_eq!(content, "Calling the tool.");
    assert_eq!(calls, [r#"get_weather {"city":"Oslo"}"#.to_owned()]);
}
