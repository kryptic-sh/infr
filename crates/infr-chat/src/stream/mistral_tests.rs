use super::*;
use crate::{ChatStream, OutputFormat};

fn mistral_stream(tools: Option<crate::ToolSchemas>) -> ChatStream {
    ChatStream::new(tools, true, OutputFormat::Mistral { call_id: false })
}

/// `text` with `<T>`, `<A>`, `<I>`, `<R>` and `</R>` as the marker characters.
fn marked(text: &str) -> String {
    [
        ("<T>", Marker::ToolCalls),
        ("<A>", Marker::Args),
        ("<I>", Marker::CallId),
        ("<R>", Marker::Think),
        ("</R>", Marker::ThinkEnd),
    ]
    .into_iter()
    .fold(text.to_owned(), |t, (tag, m)| {
        t.replace(tag, &m.as_char().to_string())
    })
}

/// Reasoning, content and `name args` calls, in the order of the deltas.
fn read(pieces: &[&str], tools: bool) -> (String, String, Vec<String>) {
    let tools = tools.then(crate::ToolSchemas::default);
    let mut stream = mistral_stream(tools);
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

/// Every way of cutting the reply in two gives the same result.
fn read_split(reply: &str) -> (String, String, Vec<String>) {
    let reply = marked(reply);
    let whole = read(&[&reply], true);
    for (at, _) in reply.char_indices().skip(1) {
        let (a, b) = reply.split_at(at);
        assert_eq!(read(&[a, b], true), whole, "cut at {at}");
    }
    whole
}

#[test]
fn calls_split_anywhere_are_the_same_calls() {
    let got = read_split("Sure, one moment.<T>f<A>{\"a\": {\"b\": \"}\"}}<T>g<A> {}");
    assert_eq!(
        got,
        (
            String::new(),
            "Sure, one moment.".to_owned(),
            vec![r#"f {"a":{"b":"}"}}"#.to_owned(), "g {}".to_owned()]
        )
    );
}

#[test]
fn a_call_id_before_the_arguments_is_not_part_of_the_name() {
    let (_, content, calls) = read_split("<T>f<I>abc123XYZ<A>{\"a\":1}");
    assert_eq!(
        (content.as_str(), calls),
        ("", vec![r#"f {"a":1}"#.to_owned()])
    );
}

#[test]
fn reasoning_ends_at_its_closer_or_at_a_call() {
    assert_eq!(
        read_split("<R>hm</R>yes"),
        ("hm".to_owned(), "yes".to_owned(), vec![])
    );
    assert_eq!(
        read_split("<R>hm<T>f<A>{}"),
        ("hm".to_owned(), String::new(), vec!["f {}".to_owned()])
    );
}

/// Nothing a model writes is lost: what is not a complete call is content.
#[test]
fn a_malformed_or_cut_call_is_content() {
    for (reply, content) in [
        ("<T>f<A>{\"a\": ", "f{\"a\": "),
        ("<T>f<A>{\"a\": }", "f{\"a\": }"),
        ("<T>f<A>[1]", "f[1]"),
        ("<T>f", "f"),
        ("<T>[{\"name\": \"f\"}]", "[{\"name\": \"f\"}]"),
        ("<T><A>{}", "{}"),
        ("<T>f<I>abc<A>1", "fabc1"),
        ("<T>f<A>{\"a\":<A>1}", "f{\"a\":1}"),
    ] {
        let (_, got, calls) = read_split(reply);
        assert_eq!((got.as_str(), calls), (content, vec![]), "{reply}");
    }
    let (_, content, calls) = read_split("<T>f<A>{\"a\"<T>g<A>{}");
    assert_eq!(content, "f{\"a\"");
    assert_eq!(calls, ["g {}"]);
}

/// Marked arguments are JSON, so a `'` quotes nothing in them: an object that holds one closes,
/// and is content then, not at the reply's end.
#[test]
fn a_single_quoted_object_is_content_as_soon_as_it_closes() {
    let mut stream = mistral_stream(Some(crate::ToolSchemas::default()));
    let mut content = String::new();
    stream.push(&marked("<T>f<A>{'a': 1}"), &mut |d| {
        if let Delta::Content(t) = d {
            content.push_str(&t);
        }
    });
    assert_eq!(content, "f{'a': 1}");
}

/// An over-long name or arguments are given up while the reply still runs, not held to its end.
#[test]
fn a_call_is_not_held_without_bound() {
    let long = "a".repeat(CALL_NAME_MAX_BYTES + 1);
    let args = format!("{{\"a\":\"{}", "a".repeat(CALL_ARGS_MAX_BYTES));
    for pieces in [vec!["<T>", &long], vec!["<T>f<A>", &args]] {
        let mut stream = mistral_stream(Some(crate::ToolSchemas::default()));
        let mut shown = 0;
        for p in &pieces {
            stream.push(&marked(p), &mut |d| {
                if let Delta::Content(t) = d {
                    shown += t.len();
                }
            });
        }
        assert!(shown > CALL_NAME_MAX_BYTES, "{shown}");
    }
    // Whitespace is no name, before one or after it. What is held bounds what the next piece can
    // cost.
    for lead in ["", "f"] {
        let mut stream = MarkedStream::new(Some(crate::ToolSchemas::default()), 0);
        let mut shown = 0;
        let mut on_delta = |d| {
            if let Delta::Content(t) = d {
                shown += t.len();
            }
        };
        stream.push(&marked(&format!("<T>{lead}")), Vec::new(), &mut on_delta);
        let spaces = 4 * CALL_NAME_MAX_BYTES;
        for _ in 0..spaces {
            stream.push(" ", Vec::new(), &mut on_delta);
            let held = stream.held.len();
            assert!(held <= CALL_NAME_MAX_BYTES, "{lead:?}: {held}");
        }
        assert_eq!(shown, lead.len() + spaces, "{lead:?}");
    }
    let deep = format!("<T>f<A>{}{}", "{\"a\":".repeat(10_000), "}".repeat(10_000));
    assert!(read(&[&deep], true).2.is_empty());
}

#[test]
fn without_tools_a_call_is_text_and_reasoning_is_still_split() {
    assert_eq!(
        read(&["<R>r</R>a<T>f<A>{}"], false),
        ("r".to_owned(), "af{}".to_owned(), vec![])
    );
}

/// What precedes the first marker is read as any reply is.
#[test]
fn text_before_the_first_marker_goes_out_whole() {
    let (_, content, calls) = read(&["A long enough preamble to be held back<T>f<A>{}"], true);
    assert_eq!(content, "A long enough preamble to be held back");
    assert_eq!(calls, ["f {}"]);
}

#[test]
fn logprobs_ride_content_and_not_calls_or_reasoning() {
    let lp = |token| crate::TokenLogprob {
        token,
        text: String::new(),
        bytes: Vec::new(),
        logprob: -0.5,
        top: Vec::new(),
    };
    let mut stream = mistral_stream(Some(crate::ToolSchemas::default()));
    let mut seen = Vec::new();
    let mut on_delta = |d| match d {
        Delta::Logprob(lp) => seen.push(lp.token),
        Delta::Content(_) => seen.push(0),
        _ => {}
    };
    for (i, piece) in [
        "<R>", "r", "</R>", "a", "<T>", "f", "<A>", "{}", "\n", "<T>", "f", "<A>", "{}", "b",
    ]
    .into_iter()
    .enumerate()
    {
        let i = u32::try_from(i).unwrap() + 1;
        stream.push_with_logprobs(&marked(piece), vec![lp(i)], &mut on_delta);
    }
    stream.finish(&mut on_delta);
    // The whitespace between the calls is neither content nor a call's: its entry goes nowhere.
    assert_eq!(seen, [4, 0, 14, 0]);
}

/// A byte the first marker cuts short comes as U+FFFD in the marker's own piece, which carries the
/// entry of the token that held it.
#[test]
fn a_character_the_first_marker_cuts_short_keeps_its_logprob() {
    let lp = crate::TokenLogprob {
        token: 1,
        text: String::new(),
        bytes: Vec::new(),
        logprob: -0.5,
        top: Vec::new(),
    };
    let mut stream = mistral_stream(Some(crate::ToolSchemas::default()));
    let (mut content, mut seen) = (String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Content(t) => content.push_str(&t),
        Delta::Logprob(lp) => seen.push(lp.token),
        _ => {}
    };
    stream.push_with_logprobs(&marked("\u{FFFD}<T>"), vec![lp], &mut on_delta);
    stream.finish(&mut on_delta);
    assert_eq!(
        (content.as_str(), seen.as_slice()),
        ("\u{FFFD}", [1].as_slice())
    );
}

/// An id is not part of the name or the arguments, whatever it holds.
#[test]
fn a_brace_in_an_id_does_not_lose_the_call() {
    let (_, content, calls) = read_split("<T>f<I>a{b<A>{\"a\":1}");
    assert_eq!(
        (content.as_str(), calls),
        ("", vec![r#"f {"a":1}"#.to_owned()])
    );
}

/// A model whose template writes calls another way has its markers dropped, so what it wrote is
/// read as it always was.
#[test]
fn markers_are_dropped_for_another_format() {
    let tools = crate::ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "f"}}
    ]));
    for reply in [
        "<R>hm</R><tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>",
        "<T>{\"name\": \"f\", \"arguments\": {}}",
        "<think>a<R>b</think><tool_call>{\"name\": \"f\"}</tool_call>",
    ] {
        let mut stream = ChatStream::new(Some(tools.clone()), true, OutputFormat::Tagged);
        let mut calls = Vec::new();
        let mut on_delta = |d| {
            if let Delta::ToolCall { name, .. } = d {
                calls.push(name);
            }
        };
        for c in marked(reply).chars() {
            stream.push(&c.to_string(), &mut on_delta);
        }
        stream.finish(&mut on_delta);
        assert_eq!(calls, ["f"], "{reply}");
    }
}

/// A declared name is waited for however it arrives, whatever it holds.
#[test]
fn a_declared_name_that_arrives_in_pieces_is_still_its_call() {
    let long = "n".repeat(300);
    for name in ["a{b}", "with space", long.as_str()] {
        let tools = crate::ToolSchemas::from_tools(&serde_json::json!([
            {"type": "function", "function": {"name": name}}
        ]));
        let mut stream = mistral_stream(Some(tools));
        let (mut content, mut calls) = (String::new(), Vec::new());
        let mut on_delta = |d| match d {
            Delta::Content(t) => content.push_str(&t),
            Delta::ToolCall { name, .. } => calls.push(name),
            _ => {}
        };
        for c in marked(&format!("<T>{name}<A>{{}}")).chars() {
            stream.push(&c.to_string(), &mut on_delta);
        }
        stream.finish(&mut on_delta);
        assert_eq!((content.as_str(), calls), ("", vec![name.to_owned()]));
    }
}
