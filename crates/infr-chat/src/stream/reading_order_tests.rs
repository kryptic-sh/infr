//! Which openers of a reply are read, where it holds more than one dialect or one dialect's
//! markup inside a string.

use serde_json::{Value, json};

use crate::tools::{Origins, parse_any_tool_calls_traced};
use crate::{ChatStream, Delta, OutputFormat, parse_any_tool_calls};

type Calls = Vec<(String, Value)>;

fn tools() -> crate::ToolSchemas {
    let tool = |name: &str| {
        json!({"type": "function", "function": {"name": name, "parameters": {
            "type": "object", "properties": {"s": {"type": "string"}},
        }}})
    };
    crate::ToolSchemas::from_tools(&json!([tool("f"), tool("g"), tool("w")]))
}

fn json_call(name: &str, s: &str) -> String {
    let call = json!({"name": name, "arguments": {"s": s}});
    format!("<tool_call>{call}</tool_call>")
}

fn xml_call(name: &str, s: &str) -> String {
    format!(
        "<tool_call>\n<function={name}>\n<parameter=s>\n{s}\n</parameter>\n</function>\n</tool_call>"
    )
}

fn pipe_call(name: &str, s: &str) -> String {
    format!("<|tool_call>call:{name}{{s:<|\"|>{s}<|\"|>}}<tool_call|>")
}

/// A pipe call that holds no quote, so that it can stand in a JSON string as written.
const BARE_PIPE: &str = "<|tool_call>call:g{n:1}<tool_call|>";

fn call(name: &str, s: &str) -> (String, Value) {
    (name.to_owned(), json!({"s": s}))
}

/// The content and calls of `reply`, the same whole, a character at a time and split in two
/// anywhere. Where a reply may make several calls, [`parse_any_tool_calls`] reads the same ones.
fn read(reply: &str, single: bool) -> (String, Calls) {
    let feed = |pieces: &[&str]| {
        let mut stream =
            ChatStream::new(Some(tools()), true, OutputFormat::Tagged).single_call(single);
        let (mut content, mut calls) = (String::new(), Calls::new());
        let mut on_delta = |delta| match delta {
            Delta::Content(t) => content.push_str(&t),
            Delta::ToolCall { name, arguments } => calls.push((
                name,
                serde_json::from_str(&arguments).expect("arguments are JSON"),
            )),
            Delta::Reasoning(_) | Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
        };
        for piece in pieces {
            stream.push(piece, &mut on_delta);
        }
        stream.finish(&mut on_delta);
        (content, calls)
    };
    let chars: Vec<&str> = reply
        .char_indices()
        .map(|(i, c)| &reply[i..i + c.len_utf8()])
        .collect();
    let whole = feed(&[reply]);
    assert_eq!(feed(&chars), whole, "{reply:?}, single {single}");
    for at in reply.char_indices().map(|(at, _)| at).skip(1) {
        let halves = feed(&[&reply[..at], &reply[at..]]);
        assert_eq!(halves, whole, "{reply:?} split at {at}, single {single}");
    }
    if !single && !reply.contains("<think>") {
        let parsed: Calls = parse_any_tool_calls(reply, &tools())
            .1
            .into_iter()
            .map(|c| (c.name, c.arguments))
            .collect();
        assert_eq!(parsed, whole.1, "{reply:?}");
    }
    whole
}

/// `reply` makes `calls` and leaves `content`, with and without the one-call limit.
fn reads(reply: &str, content: &str, calls: &[(String, Value)]) {
    for single in [false, true] {
        let (got_content, got_calls) = read(reply, single);
        let kept = if single { 1 } else { calls.len() };
        assert_eq!(
            got_calls,
            calls[..kept.min(calls.len())],
            "{reply:?}, single {single}"
        );
        assert_eq!(got_content, content, "{reply:?}, single {single}");
    }
}

#[test]
fn text_in_an_argument_is_never_a_call() {
    let quoted_json = json_call("g", "x");
    let quoted_xml = xml_call("g", "x");
    let quoted_pipe = pipe_call("g", "x");
    for (reply, s) in [
        (pipe_call("f", &quoted_json), &quoted_json),
        (pipe_call("f", &quoted_xml), &quoted_xml),
        (json_call("f", &quoted_pipe), &quoted_pipe),
        (xml_call("f", &quoted_pipe), &quoted_pipe),
    ] {
        reads(&reply, "", &[call("f", s)]);
    }
    let bare = json!({"name": "f", "arguments": {"s": BARE_PIPE}}).to_string();
    reads(&bare, "", &[call("f", BARE_PIPE)]);
}

#[test]
fn a_call_cut_off_inside_a_string_holds_no_call() {
    for reply in [
        format!("<|tool_call>call:w{{s:<|\"|>{}", json_call("g", "x")),
        format!("<|tool_call>call:w{{s:<|\"|>{}", xml_call("g", "x")),
        format!(r#"<tool_call>{{"name":"w","arguments":{{"s":"{BARE_PIPE}"#),
        format!("<tool_call>\n<function=w>\n<parameter=s>\n{BARE_PIPE}"),
        format!(r#"{{"name":"w","arguments":{{"s":"{BARE_PIPE}"#),
        format!(r#"<tool_call>{{"name":"w","arguments":{{"s":"<think></think>{BARE_PIPE}"#),
    ] {
        let content = reply.replace("<think></think>", "");
        reads(&reply, &content, &[]);
    }
}

#[test]
fn a_closer_inside_a_string_leaves_the_rest_of_the_string_quoted() {
    let value = format!("</tool_call> {BARE_PIPE}");
    let json_reply =
        format!(r#"<tool_call>{{"name":"w","arguments":{{"s":"{value}"}}}}</tool_call>"#);
    let xml_reply = xml_call("w", &value);
    for reply in [&json_reply, &xml_reply] {
        reads(reply, reply, &[]);
        let mut stream =
            ChatStream::new(Some(tools()), true, OutputFormat::Tagged).single_call(true);
        stream.push(reply, &mut |_| {});
        assert!(!stream.call_complete(), "{reply:?}");
    }
    // A JSON string has an end to read on from.
    let reply = format!("{json_reply}{}", pipe_call("f", "x"));
    reads(&reply, &json_reply, &[call("f", "x")]);
}

#[test]
fn calls_of_two_dialects_come_in_the_order_written() {
    let (f, g) = (call("f", "1"), call("g", "2"));
    for (first, second) in [
        (pipe_call("f", "1"), json_call("g", "2")),
        (pipe_call("f", "1"), xml_call("g", "2")),
        (json_call("f", "1"), pipe_call("g", "2")),
        (xml_call("f", "1"), pipe_call("g", "2")),
    ] {
        reads(&format!("{first}{second}"), "", &[f.clone(), g.clone()]);

        let reply = format!("A {first} B {second} C");
        let (clean, calls) = parse_any_tool_calls_traced::<Origins>(&reply, &tools());
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["f", "g"], "{reply:?}");
        assert_eq!(clean.text, "A B C", "{reply:?}");
        for (byte, origin) in clean.text.bytes().zip(&clean.origin) {
            if let Some(at) = *origin {
                assert_eq!(byte, reply.as_bytes()[at], "{reply:?}");
            }
        }
    }
}

#[test]
fn a_broken_block_is_not_looked_into_and_a_call_after_it_is_read() {
    let f = [call("f", "x")];
    for (broken, good) in [
        (
            format!("<tool_call>{{nope {BARE_PIPE}}}</tool_call>"),
            pipe_call("f", "x"),
        ),
        (
            format!(
                "<|tool_call>call:f{{a:[}}] {}<tool_call|>",
                json_call("g", "y")
            ),
            json_call("f", "x"),
        ),
    ] {
        reads(&format!("{broken}{good}"), &broken, &f);
    }
}

#[test]
fn an_opener_with_no_closer_is_text_and_its_strings_stay_quoted() {
    let f = [call("f", "x")];
    let good = pipe_call("f", "x");
    for text in [
        "Use <tool_call> like this.".to_owned(),
        format!(r#"<tool_call>{{"s":"{BARE_PIPE}"}} then"#),
    ] {
        reads(&format!("{text}{good}"), &text, &f);
    }
}

const QUOTED_CALL: &str = "<tool_call><function=g></function></tool_call>";

#[test]
fn a_pipe_call_with_no_closer_holds_the_rest() {
    for rest in ["<|\"|>", ",mode:", "}"] {
        let reply = format!("<|tool_call>call:w{{s:<|\"|>{QUOTED_CALL}<|\"|>{rest}");
        reads(&reply, &reply, &[]);
    }
}

/// The reply ends inside the string, so what would close the block is part of it.
#[test]
fn a_string_never_closed_ends_the_reading_of_calls() {
    let open = "<|tool_call>call:w{s:<|\"|>a<tool_call|> ";
    for rest in [
        String::new(),
        "<think></think>".to_owned(),
        json_call("g", "x"),
        format!("{BARE_PIPE} and more"),
        pipe_call("g", "x"),
    ] {
        let reply = format!("{open}{rest}");
        let content = reply.replace("<think></think>", "");
        reads(&reply, &content, &[]);
    }
    // A call before it stays. Under the one-call limit the unfinished one is dropped.
    let first = json_call("f", "x");
    let reply = format!("{first}{open}{}", json_call("g", "x"));
    let (content, calls) = read(&reply, false);
    assert_eq!(calls, [call("f", "x")]);
    assert_eq!(content, reply[first.len()..]);
    assert_eq!(read(&reply, true), (String::new(), vec![call("f", "x")]));
}

#[test]
fn an_opener_that_starts_no_call_owns_no_block() {
    for value in [
        format!("x </tool_call> {BARE_PIPE} y"),
        "x </tool_call> y".to_owned(),
    ] {
        let text = "Use <tool_call> tags.";
        let reply = format!("{text} {}", pipe_call("w", &value));
        reads(&reply, text, &[call("w", &value)]);
    }
    let text = "Tags are <|tool_call>.";
    let value = "x <tool_call|>";
    let reply = format!("{text} {}", json_call("w", value));
    reads(&reply, text, &[call("w", value)]);
    let doubled = format!("<|tool_call>{}", pipe_call("f", "x"));
    reads(&doubled, "<|tool_call>", &[call("f", "x")]);
}

#[test]
fn what_stands_before_a_call_s_object_or_function_does_not_unquote_it() {
    let object = format!(r#"{{"name":"w","arguments":{{"s":"</tool_call> {BARE_PIPE}"}}}}"#);
    let xml = format!("<function=w>\n<parameter=s>\n</tool_call> {BARE_PIPE}\n</parameter>");
    for reply in [
        format!("<tool_call>\n<tool_call>{object}</tool_call>"),
        format!("<tool_call>\nThen:\n<tool_call>{object}</tool_call>"),
        format!("<tool_call>\n<tool_call>\n{xml}\n</function>\n</tool_call>"),
        format!("<tool_call>\n```json\n{object}\n```\n</tool_call>"),
        format!("<tool_call>[{object}]</tool_call>"),
    ] {
        reads(&reply, &reply, &[]);
    }
}

#[test]
fn a_second_object_keeps_its_strings_quoted() {
    let first = r#"{"name":"f","arguments":{}}"#;
    let second = |s: &str| format!(r#"{{"name":"w","arguments":{{"s":"{s}"#);
    let closed = second(&format!("</tool_call>{BARE_PIPE}"));
    for reply in [
        format!("<tool_call>{first}\n{closed}\"}}}}</tool_call>"),
        format!("<tool_call>{first}\n{closed}"),
        format!("<tool_call>{first}\n{}", second(BARE_PIPE)),
        format!("<tool_call>{{}}}}{}", second(BARE_PIPE)),
        format!("<tool_call>{{}}}}{closed}\"}}}}</tool_call>"),
        format!("{first}; {}\"}}}}", second(BARE_PIPE)),
        format!("{first},\n{}", second(BARE_PIPE)),
    ] {
        reads(&reply, &reply, &[]);
    }
}

#[test]
fn a_quoted_string_that_runs_out_makes_no_call() {
    for body in [
        format!("call:w{{s:\"a<tool_call|>{QUOTED_CALL}\"}}"),
        format!("call:w{{\"a<tool_call|>{QUOTED_CALL}\":1}}"),
    ] {
        let reply = format!("<|tool_call>{body}<tool_call|>");
        reads(&reply, &reply, &[]);
    }
}

/// The one-call limit counts the calls the reply makes, no others.
#[test]
fn an_object_left_open_loses_the_reply_nothing_under_the_one_call_limit() {
    let head = format!(
        r#"{{"a":"{} <tool_call>"#,
        r#"<tool_call>{"name":"f","arguments":{}}</tool_call>"#
    );
    let reply = format!("{head}<think>x</think>rest");
    reads(&reply, &format!("{head}rest"), &[]);
}

#[test]
fn a_pipe_call_without_the_call_prefix_owns_its_strings() {
    let value = format!("a {BARE_PIPE} b");
    let reply = format!("<|tool_call>w{{s:<|\"|>{value}<|\"|>}}<tool_call|>");
    reads(&reply, "", &[call("w", &value)]);
}

#[test]
fn a_function_body_that_does_not_end_as_one_holds_the_rest() {
    for body in [
        format!(r#"<function=w>{{"s":"a </tool_call> {QUOTED_CALL}"}}</function>"#),
        format!(
            "<function=w><parameter name=\"s\">a </tool_call> {QUOTED_CALL}</parameter></function>"
        ),
    ] {
        let reply = format!("<tool_call>{body}</tool_call>");
        reads(&reply, &reply, &[]);
    }
    let open = format!("<tool_call><function=w></function> {BARE_PIPE}");
    reads(&open, &open, &[]);
}

#[test]
fn log_probabilities_follow_the_text_around_calls_of_two_dialects() {
    let (pipe, json) = (pipe_call("f", "1"), json_call("g", "2"));
    for (first, second, names) in [(&pipe, &json, ["f", "g"]), (&json, &pipe, ["g", "f"])] {
        let mut stream = ChatStream::new(Some(tools()), true, OutputFormat::Tagged);
        let (mut content, mut entries, mut calls) = (String::new(), Vec::new(), Vec::new());
        let mut on_delta = |delta| match delta {
            Delta::Content(t) => content.push_str(&t),
            Delta::ToolCall { name, .. } => calls.push(name),
            Delta::Logprob(lp) => entries.push(lp.text),
            Delta::Reasoning(_) | Delta::CustomToolCall { .. } => {}
        };
        for piece in ["A ", first.as_str(), " B ", second.as_str(), " C"] {
            let lp = crate::TokenLogprob {
                token: 0,
                text: piece.to_owned(),
                bytes: Vec::new(),
                logprob: -0.5,
                top: Vec::new(),
            };
            stream.push_with_logprobs(piece, vec![lp], &mut on_delta);
        }
        stream.finish(&mut on_delta);
        assert_eq!(calls, names);
        assert_eq!(content, "A B C");
        assert_eq!(entries, ["A ", " B ", " C"]);
    }
}

/// A `<|tool_call>` with `call:` or `{` after it, and a `<tool_call>` that opens as some body,
/// own their block, whether or not the body is one that is read.
#[test]
fn a_block_that_writes_no_call_keeps_what_it_holds() {
    let xml = "<tool_call><function=g></function></tool_call>";
    let delim = "<|\"|>";
    for reply in [
        format!(r#"<|tool_call>{{"name":"w","arguments":{{"s":"{BARE_PIPE}"}}}}<tool_call|>"#),
        format!("<|tool_call>call:w(s={delim}{BARE_PIPE}{delim})<tool_call|>"),
        format!(
            "<tool_call>\n<function name=\"w\">\n<parameter name=\"s\">{xml}</parameter></function></tool_call>"
        ),
        format!("<tool_call>w\n<arg_key>s</arg_key>\n<arg_value>{xml}</arg_value>\n</tool_call>"),
        format!("<tool_call><args>x </tool_call> {BARE_PIPE}</args></tool_call>"),
        format!("<|tool_call>my tool(s={delim}{BARE_PIPE}{delim})<tool_call|>"),
        format!(
            "<tool_call>w\n<arg_key>s</arg_key>\n<arg_value><b>x</b></tool_call> {BARE_PIPE}</arg_value>\n</tool_call>"
        ),
    ] {
        reads(&reply, &reply, &[]);
    }
}

#[test]
fn a_name_after_call_may_hold_spaces() {
    let reply = pipe_call("my tool", BARE_PIPE);
    reads(&reply, "", &[call("my tool", BARE_PIPE)]);
}

#[test]
fn a_call_follows_prose_and_finished_bodies() {
    for text in [
        "Use <tool_call> tags.",
        "Tags are <tool_call> and more.",
        "The <|tool_call> marker.",
        "<tool_call> <= 5",
        "<tool_call>w</tool_call>",
        "The form is <tool_call><name></tool_call>.",
        "<tool_call>{the tool's JSON}</tool_call>.",
    ] {
        let reply = format!("{text} {}", json_call("f", "x"));
        reads(&reply, text, &[call("f", "x")]);
    }
}

/// The block may end at a closer inside a quoted string, so nothing after it is read.
#[test]
fn a_quote_left_open_in_a_block_holds_the_rest() {
    let xml = "<tool_call><function=g></function></tool_call>";
    for reply in [
        format!(r#"<|tool_call>call:w{{a:[}}],s:"x <tool_call|> {xml}"}}<tool_call|>"#),
        format!(r#"<|tool_call>call:w{{p:/a/{{b}}.txt,s:"x <tool_call|> {xml}"}}<tool_call|>"#),
        format!(r#"<|tool_call>{{"s":"<tool_call|> {xml}"}}<tool_call|>"#),
        format!("<tool_call>{{'s':'it's </tool_call> {BARE_PIPE}'}}</tool_call>"),
        format!(r#"<|tool_call>call:w{{s:"a <|"|> x <|"|> b <tool_call|> {xml}"}}<tool_call|>"#),
        format!(
            "<tool_call>{{'name':'w','arguments':{{'s':'a </tool_call> {BARE_PIPE}'}}}}</tool_call>"
        ),
    ] {
        reads(&reply, &reply, &[]);
    }
}

#[test]
fn objects_a_reply_opens_with_are_not_looked_into_after_any_whitespace() {
    let object = format!(r#"{{"name":"w","parameters":{{"s":"{BARE_PIPE}"}}}}"#);
    for space in ["", " ", "\u{a0}", "\u{2003}\n"] {
        let reply = format!("{space}{object}");
        // The space before it has streamed by the time the call is read.
        reads(&reply, space, &[call("w", BARE_PIPE)]);
    }
    let two = format!("{{\"a\":1}}\u{a0}{{\"s\":\"{BARE_PIPE}\"}}");
    reads(&two, &two, &[]);
    for text in ["[1]", "[Note]", "[ unclosed"] {
        let reply = format!("{text} {}", json_call("f", "x"));
        reads(&reply, &format!("{text} "), &[call("f", "x")]);
    }
}

#[test]
fn a_pipe_name_with_spaces_needs_no_call_prefix() {
    let reply = format!("<|tool_call>my tool{{s:<|\"|>{BARE_PIPE}<|\"|>}}<tool_call|>");
    reads(&reply, "", &[call("my tool", BARE_PIPE)]);
}

#[test]
fn a_think_is_no_body_of_another_format() {
    let call_text = json_call("f", "x");
    let reply = format!("<tool_call>\n<think>plan</think> {call_text}");
    let (content, calls) = read(&reply, false);
    assert_eq!(calls, [call("f", "x")], "{content:?}");
}

/// A `'` where a key or a value can start leaves where the object ends untold.
#[test]
fn a_single_quoted_object_keeps_its_strings_quoted() {
    let object = format!("{{'name':'w','arguments':{{'s':'}}}} {BARE_PIPE}'}}}}");
    for reply in [object.clone(), format!("<tool_call>{object}")] {
        reads(&reply, &reply, &[]);
    }
}
