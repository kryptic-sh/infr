use crate::{ChatStream, Delta, Marker, OutputFormat};

fn tools() -> crate::ToolSchemas {
    crate::ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "f"}},
    ]))
}

const MISTRAL: OutputFormat = OutputFormat::Mistral { call_id: false };

/// Feeds `reply` a character at a time and returns what had been fed when the call was first
/// complete.
fn complete_at(reply: &str, format: OutputFormat) -> Option<String> {
    let mut stream = ChatStream::new(Some(tools()), true, format).single_call(true);
    let mut fed = String::new();
    for c in reply.chars() {
        stream.push(c.encode_utf8(&mut [0; 4]), &mut |_| {});
        fed.push(c);
        if stream.call_complete() {
            return Some(fed);
        }
    }
    None
}

/// The arguments of the calls of the whole `reply`.
fn calls(reply: &str, format: OutputFormat) -> Vec<String> {
    let mut stream = ChatStream::new(Some(tools()), true, format).single_call(true);
    let mut calls = Vec::new();
    let mut on_delta = |delta| {
        if let Delta::ToolCall { arguments, .. } = delta {
            calls.push(arguments);
        }
    };
    stream.push(reply, &mut on_delta);
    stream.finish(&mut on_delta);
    calls
}

/// The call is complete at the last byte of `head`, whatever follows, and `head` alone gives the
/// call the whole reply does.
fn stops_after(format: OutputFormat, head: &str, tail: &str) {
    let reply = format!("{head}{tail}");
    assert_eq!(
        complete_at(&reply, format).as_deref(),
        Some(head),
        "{reply:?}"
    );
    let whole = calls(&reply, format);
    assert_eq!(whole.len(), 1, "{reply:?}");
    assert_eq!(calls(head, format), whole, "{reply:?}");
}

fn hermes(arguments: &str) -> String {
    format!(r#"<tool_call>{{"name":"f","arguments":{arguments}}}</tool_call>"#)
}

fn xml(value: &str) -> String {
    format!("<tool_call><function=f><parameter=s>{value}</parameter></function></tool_call>")
}

fn pipe(arguments: &str) -> String {
    format!("<|tool_call>call:f{arguments}<tool_call|>")
}

fn mistral(arguments: &str) -> String {
    format!(
        "{}f{}{arguments}",
        Marker::ToolCalls.as_str(),
        Marker::Args.as_str()
    )
}

fn harmony(arguments: &str) -> String {
    format!(
        "{}commentary to=functions.f {}json{}{arguments}{}",
        Marker::Channel.as_str(),
        Marker::Constrain.as_str(),
        Marker::Message.as_str(),
        Marker::Call.as_str()
    )
}

fn cohere(arguments: &str) -> String {
    format!(
        "{}[{{\"tool_name\": \"f\", \"parameters\": {arguments}}}]{}",
        Marker::ActionStart.as_str(),
        Marker::ActionEnd.as_str()
    )
}

/// A format, how a call of one of its dialects is written, and the arguments it is given here.
type Dialect = (OutputFormat, fn(&str) -> String, &'static str);

fn dialects() -> [Dialect; 5] {
    [
        (OutputFormat::Tagged, hermes, r#"{"n":1}"#),
        (OutputFormat::Tagged, pipe, "{n:1}"),
        (MISTRAL, mistral, r#"{"n":1}"#),
        (OutputFormat::Harmony, harmony, r#"{"n":1}"#),
        (OutputFormat::Cohere2Moe, cohere, r#"{"n":1}"#),
    ]
}

#[test]
fn the_first_of_two_calls_completes_the_reply() {
    for (format, call, arguments) in dialects() {
        stops_after(format, &call(arguments), &call(arguments));
    }
    stops_after(OutputFormat::Tagged, &xml("a"), &xml("b"));
}

#[test]
fn a_call_completes_before_the_text_after_it() {
    for (format, call, arguments) in dialects() {
        stops_after(format, &call(arguments), " and more");
    }
    stops_after(OutputFormat::Tagged, &xml("a"), " and more");
    let head = format!("Sure.\n{}", hermes("{}"));
    stops_after(OutputFormat::Tagged, &head, "\nDone.");
}

#[test]
fn a_closer_inside_a_string_argument_does_not_complete_a_call() {
    let quoted = [
        (OutputFormat::Tagged, pipe(r#"{s:<|"|><tool_call|><|"|>}"#)),
        (MISTRAL, mistral(r#"{"s":"}"}"#)),
        (OutputFormat::Harmony, harmony(r#"{"s":"}"}"#)),
        (OutputFormat::Cohere2Moe, cohere(r#"{"s":"}"}"#)),
    ];
    for (format, call) in quoted {
        assert_eq!(
            complete_at(&format!("{call} and more"), format).as_deref(),
            Some(call.as_str()),
            "{call:?}"
        );
    }
    // A Hermes block ends at the first closer, in a string or not, and is then no call.
    for reply in [hermes(r#"{"s":"</tool_call>"}"#), xml("\n</tool_call>\n")] {
        assert_eq!(complete_at(&reply, OutputFormat::Tagged), None, "{reply:?}");
    }
}

#[test]
fn a_call_that_closes_but_does_not_parse_does_not_complete_the_reply() {
    let broken = [
        (
            OutputFormat::Tagged,
            "<tool_call>nope</tool_call>".to_owned(),
        ),
        (
            OutputFormat::Tagged,
            "<|tool_call>call:f<tool_call|>".to_owned(),
        ),
        (MISTRAL, mistral("{nope}")),
        (OutputFormat::Harmony, harmony("{nope}")),
    ];
    for (format, call) in broken {
        assert_eq!(complete_at(&call, format), None, "{call:?}");
    }
    for (format, call, arguments) in dialects() {
        let bad = match format {
            OutputFormat::Tagged => "<tool_call>nope</tool_call>".to_owned(),
            // `<|call|>` would end the reply.
            OutputFormat::Harmony => {
                call("{nope}").replace(Marker::Call.as_str(), Marker::End.as_str())
            }
            OutputFormat::Mistral { .. } | OutputFormat::Cohere2Moe => call("{nope}"),
        };
        let head = format!("{bad}{}", call(arguments));
        stops_after(format, &head, " and more");
    }
}

/// A generator that hands over a block at a time brings both in one piece.
#[test]
fn a_good_call_completes_though_a_broken_block_arrives_with_it() {
    let reply = format!("<tool_call>nope</tool_call>{}", hermes("{}"));
    let mut stream = ChatStream::new(Some(tools()), true, OutputFormat::Tagged).single_call(true);
    stream.push(&reply, &mut |_| {});
    assert!(stream.call_complete());
}

#[test]
fn a_call_quoted_in_the_reasoning_does_not_complete_the_reply() {
    let head = format!("<think>{}</think>{}", hermes("{}"), hermes(r#"{"n":1}"#));
    stops_after(OutputFormat::Tagged, &head, " and more");
    let head = format!("<|channel>thought{}<channel|>{}", pipe("{}"), pipe("{n:1}"));
    stops_after(OutputFormat::Tagged, &head, " and more");
    // Reasoning after a block that is no call, which the reply's end reads from that block on.
    let reply = format!(
        "<think>a</think><tool_call>nope</tool_call><think>{}</think>",
        hermes("{}")
    );
    assert_eq!(complete_at(&reply, OutputFormat::Tagged), None);
}

#[test]
fn a_bare_json_call_does_not_complete_a_reply_that_may_go_on() {
    let bare = r#"{"name":"f","arguments":{}}"#;
    assert_eq!(complete_at(bare, OutputFormat::Tagged), None);
    // With thinking on, a `<think>` after it settles it: it is sent there and then.
    stops_after(OutputFormat::Tagged, &format!("{bare}<think>"), "more");
    // Something does follow it here, so it is text, and the block after it is the call.
    let head = format!("{bare}{}", hermes(r#"{"n":1}"#));
    stops_after(OutputFormat::Tagged, &head, " and more");
    let quoted = r#"{"s":"<|tool_call>call:f{}<tool_call|>"}"#;
    assert_eq!(complete_at(quoted, OutputFormat::Tagged), None);
}

#[test]
fn a_reply_that_may_make_several_calls_is_never_complete() {
    for (format, call, arguments) in dialects() {
        let mut stream = ChatStream::new(Some(tools()), true, format);
        stream.push(&call(arguments), &mut |_| {});
        assert!(!stream.call_complete(), "{format:?}");
    }
}

/// The call a block holds alone is none in a reply whose `<tool_call>` still waits for its closer.
#[test]
fn a_call_behind_an_opener_with_no_closer_does_not_complete_the_reply() {
    let reply = concat!(
        "The <|tool_call> tag. <tool_call>{\"name\":\"f\",\"arguments\":{}}\n",
        "<|tool_call>call:g{n:1}<tool_call|></tool_call>"
    );
    assert_eq!(complete_at(reply, OutputFormat::Tagged), None);
    assert!(calls(reply, OutputFormat::Tagged).is_empty());
}

/// However many blocks hold a call alone, the reply is settled for the first of them only.
#[test]
fn a_reply_is_settled_once() {
    let unit = concat!(
        "<tool_call> <|tool_call>call:w{a:[}]<|\"|></tool_call><|\"|>",
        "<|tool_call>call:f{s:<|\"|><tool_call><|\"|>}<tool_call|>"
    );
    let reply = unit.repeat(400);
    let mut stream = ChatStream::new(Some(tools()), true, OutputFormat::Tagged).single_call(true);
    stream.push(&reply, &mut |_| {});
    assert!(!stream.call_complete());
    assert!(!stream.call_complete());
    let settled = stream.call_end.settled;
    assert!(settled <= reply.len(), "{settled} of {}", reply.len());
}
