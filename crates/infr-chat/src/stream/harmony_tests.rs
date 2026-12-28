use super::*;
use crate::{ChatStream, OutputFormat, TokenLogprob};

const S: &str = "\u{FDD5}";
const E: &str = "\u{FDD6}";
const C: &str = "\u{FDD7}";
const M: &str = "\u{FDD8}";

fn stream() -> ChatStream {
    ChatStream::new(None, true, OutputFormat::Harmony)
}

fn push(stream: &mut ChatStream, piece: &str) -> Vec<Delta> {
    let mut deltas = Vec::new();
    stream.push(piece, &mut |d| deltas.push(d));
    deltas
}

/// The state stop sequences read: a header is no text of the reply.
#[test]
fn headers_are_no_text_and_analysis_is_reasoning() {
    let mut s = stream();
    let mut at = |piece: &str| {
        push(&mut s, piece);
        (s.in_message(), s.in_reasoning(), s.opening_len())
    };
    assert_eq!(at(C), (false, false, 0));
    assert_eq!(at("analysis"), (false, false, 0));
    assert_eq!(at(M), (true, true, 0));
    assert_eq!(at("hm"), (true, true, 0));
    assert_eq!(at(E), (false, false, 0));
    assert_eq!(at(&format!("{S}assistant{C}final{M}ok")), (true, false, 0));
}

/// The tokens whose text is reasoning count; markers and headers do not, and a reply cut inside
/// its reasoning counts what follows its last byte.
#[test]
fn reasoning_tokens_are_counted_apart_from_headers() {
    let pieces = [
        C,
        "analysis",
        M,
        "a",
        "b",
        E,
        S,
        "assistant",
        C,
        "final",
        M,
        "c",
    ];
    let mut s = stream();
    let mut ends = Vec::new();
    let mut end = 0;
    for p in pieces {
        push(&mut s, p);
        end += p.len();
        ends.push(end);
    }
    s.finish(&mut |_| {});
    assert_eq!(s.reasoning_tokens(0, &ends), 2);

    let mut s = stream();
    push(&mut s, &format!("{C}analysis{M}a"));
    s.finish(&mut |_| {});
    let len = C.len() + M.len() + "analysisa".len();
    assert_eq!(s.reasoning_tokens(0, &[len, len]), 2);
}

#[test]
fn logprobs_ride_content_alone() {
    let mut s = stream();
    let lp = |text: &str| TokenLogprob {
        text: text.into(),
        ..TokenLogprob::unresolved(0, 0.0, Vec::new())
    };
    let mut deltas = Vec::new();
    for piece in [
        C,
        "analysis",
        M,
        "why",
        E,
        S,
        "assistant",
        C,
        "final",
        M,
        "Par",
        "is",
    ] {
        s.push_with_logprobs(piece, vec![lp(piece)], &mut |d| deltas.push(d));
    }
    let tokens: Vec<_> = deltas
        .iter()
        .filter_map(|d| match d {
            Delta::Logprob(t) => Some(t.text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(tokens, ["Par", "is"]);
}

/// The reply of a prompt that ends inside a header begins there.
#[test]
fn a_prompt_that_opens_a_message_is_read_as_the_reply_s_opening() {
    let format = OutputFormat::Harmony;
    assert_eq!(
        format.reply_prefill("<|start|>user<|message|>a<|end|><|start|>assistant"),
        None
    );
    assert_eq!(format.reply_prefill("no markers"), None);
    let primed = format!("<|start|>assistant{}", format.answer_primer());
    let prefill = format.reply_prefill(&primed).expect("a header");
    assert_eq!(prefill, format!("{C}final{M}"));
    let mut s = stream();
    push(&mut s, &prefill);
    let deltas = push(&mut s, "{}");
    assert!(
        matches!(&deltas[..], [Delta::Content(c)] if c == "{}"),
        "{deltas:?}"
    );
}

#[test]
fn a_forced_call_is_read_back_from_its_opener() {
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "get_weather"}}
    ]));
    let format = OutputFormat::Harmony;
    let reply = format!(
        "{}get_weather \u{FDD9}json{M}{{\"city\": \"Oslo\"}}",
        format.call_opener()
    );
    let (content, calls) = format.parse_first_call(&reply, &tools);
    assert_eq!(content, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, serde_json::json!({"city": "Oslo"}));
}

fn with_tools() -> ChatStream {
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "ping"}}
    ]));
    ChatStream::new(Some(tools), true, OutputFormat::Harmony)
}

/// The content, reasoning and calls of `reply`; `cut` for one stopped before its end.
fn finished(mut stream: ChatStream, reply: &str, cut: bool) -> (String, String, Vec<String>) {
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut on_delta = |d| match d {
        Delta::Content(t) => content.push_str(&t),
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::ToolCall { name, arguments } => calls.push(name + &arguments),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    stream.push(reply, &mut on_delta);
    if cut {
        stream.cut_short();
    }
    stream.finish(&mut on_delta);
    (content, reasoning, calls)
}

#[test]
fn text_ahead_of_the_first_marker_is_the_answer_unless_it_is_a_header_s() {
    let read = |reply: &str| finished(with_tools(), reply, false);
    assert_eq!(
        read(&format!("Hello{E}")),
        ("Hello".into(), "".into(), vec![])
    );
    assert_eq!(
        read(&format!("Hi {C}final{M}x")),
        ("Hi x".into(), "".into(), vec![])
    );
    assert_eq!(
        read(&format!(" to=functions.ping{C}commentary{M}{{}}")),
        ("".into(), "".into(), vec!["ping{}".into()])
    );
}

#[test]
fn a_call_with_an_empty_body_has_no_arguments() {
    let call = format!("{C}commentary to=functions.ping{M}");
    let made = ("".into(), "".into(), vec!["ping{}".to_owned()]);
    assert_eq!(finished(with_tools(), &call, false), made);
    assert_eq!(finished(with_tools(), &format!("{call}{E}"), true), made);
    assert_eq!(
        finished(with_tools(), &call, true),
        ("".into(), "".into(), vec![])
    );
}

/// A declared name lengthens the bound, in either place a header names it, however the reply is
/// split.
#[test]
fn a_call_s_header_is_as_long_as_the_tool_s_name() {
    let name = "n".repeat(300);
    let tools = ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": name}}
    ]));
    let format = OutputFormat::Harmony;
    let constrain = "\u{FDD9}";
    let replies = [
        format!("{C}commentary to=functions.{name} {constrain}json{M}{{}}"),
        format!(" to=functions.{name}{C}commentary {constrain}json{M}{{}}"),
    ];
    let made = vec![format!("{name}{{}}")];
    for reply in &replies {
        let (content, calls) = format.parse_calls(reply, &tools);
        assert_eq!((content.as_str(), calls.len()), ("", 1), "{reply}");
        for (at, _) in reply.char_indices() {
            let mut s = ChatStream::new(Some(tools.clone()), true, format).header_names(&tools);
            let mut got = push(&mut s, &reply[..at]);
            got.extend(push(&mut s, &reply[at..]));
            s.finish(&mut |d| got.push(d));
            assert!(
                matches!(&got[..], [Delta::ToolCall { name: n, .. }] if *n == name),
                "split at {at}: {got:?}"
            );
        }
        let stream = ChatStream::new(Some(tools.clone()), true, format).header_names(&tools);
        assert_eq!(finished(stream, reply, false).2, made);
    }
}

/// A header past the bound is content from there, whatever it holds and wherever the reply is
/// split.
#[test]
fn a_header_past_the_bound_reads_alike_however_it_is_split() {
    let reply = format!("{C}final {} to=x{M}y{E}", "x".repeat(300));
    let whole = finished(with_tools(), &reply, false);
    assert!(whole.0.starts_with("final xxx"), "{whole:?}");
    for (at, _) in reply.char_indices() {
        let mut s = with_tools();
        let mut content = String::new();
        let mut on_delta = |d| {
            if let Delta::Content(t) = d {
                content.push_str(&t);
            }
        };
        s.push(&reply[..at], &mut on_delta);
        s.push(&reply[at..], &mut on_delta);
        s.finish(&mut on_delta);
        assert_eq!(content, whole.0, "split at {at}");
    }
}

/// Whitespace is no arguments.
#[test]
fn a_call_with_a_blank_body_has_no_arguments() {
    let call = format!("{C}commentary to=functions.ping{M} \n ");
    assert_eq!(
        finished(with_tools(), &call, false),
        ("".into(), "".into(), vec!["ping{}".into()])
    );
    assert_eq!(
        finished(with_tools(), &call, true),
        ("".into(), "".into(), vec![])
    );
}

/// A declared tool may be named without `functions.`; an undeclared word there is no tool.
#[test]
fn a_bare_recipient_is_a_declared_tool_or_nothing() {
    let call = |to: &str| {
        let reply = format!("{C}commentary to={to}{M}{{}}");
        finished(with_tools(), &reply, false)
    };
    assert_eq!(call("ping"), ("".into(), "".into(), vec!["ping{}".into()]));
    assert_eq!(call("other"), ("".into(), "{}".into(), vec![]));
}

/// A call that is not made goes out as reasoning, and its tokens count as such.
#[test]
fn a_refused_call_s_tokens_are_reasoning() {
    let header = format!("{C}commentary to=functions.ping{M}");
    let pieces = [header.as_str(), "{not", " json", E];
    for closed in [3, 4] {
        let mut s = with_tools();
        let (mut end, mut ends) = (0, Vec::new());
        for p in &pieces[..closed] {
            push(&mut s, p);
            end += p.len();
            ends.push(end);
        }
        // One more token, whose text a stop sequence cut off: it was never pushed here.
        ends.push(end + 4);
        s.finish(&mut |_| {});
        // The arguments', and the last one only where the reply ended inside them.
        let want = if closed == 3 { 3 } else { 2 };
        assert_eq!(s.reasoning_tokens(0, &ends), want, "{closed}");
    }
}
