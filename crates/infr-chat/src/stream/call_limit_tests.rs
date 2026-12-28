use crate::{ChatStream, Delta, OutputFormat, ToolCall};

fn tools() -> crate::ToolSchemas {
    crate::ToolSchemas::from_tools(&serde_json::json!([
        {"type": "function", "function": {"name": "f"}},
    ]))
}

/// The content, reasoning and calls' arguments of `reply`, fed in `pieces` of that many chars.
fn read(
    reply: &str,
    pieces: usize,
    format: OutputFormat,
    single: bool,
) -> (String, String, Vec<String>) {
    let mut stream = ChatStream::new(Some(tools()), true, format).single_call(single);
    let (mut content, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    let mut on_delta = |delta| match delta {
        Delta::Content(t) => content.push_str(&t),
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::ToolCall { arguments, .. } => calls.push(arguments),
        Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    let chars: Vec<char> = reply.chars().collect();
    for piece in chars.chunks(pieces) {
        stream.push(&piece.iter().collect::<String>(), &mut on_delta);
    }
    stream.finish(&mut on_delta);
    (content, reasoning, calls)
}

/// `reply` gives `content`, `reasoning` and the one call `{"n":1}`, however it is chunked.
fn one_call(format: OutputFormat, reply: &str, content: &str, reasoning: &str) {
    for pieces in [1, 7, reply.len()] {
        assert_eq!(
            read(reply, pieces, format, true),
            (
                content.to_owned(),
                reasoning.to_owned(),
                vec![r#"{"n":1}"#.to_owned()]
            ),
            "{reply:?} in pieces of {pieces}"
        );
    }
}

fn hermes(n: u32) -> String {
    format!(r#"<tool_call>{{"name":"f","arguments":{{"n":{n}}}}}</tool_call>"#)
}

fn pipe(n: u32) -> String {
    format!("<|tool_call>call:f{{n:{n}}}<tool_call|>")
}

#[test]
fn a_second_call_is_dropped_and_the_text_around_it_stays() {
    for call in [hermes, pipe] {
        let (first, second) = (call(1), call(2));
        let reply = format!("Sure.\n{first}\nand\n{second}\nDone.");
        one_call(OutputFormat::Tagged, &reply, "Sure.\nand\nDone.", "");
        let reply = format!("{first}{second}");
        one_call(OutputFormat::Tagged, &reply, "", "");
    }
}

#[test]
fn a_reply_that_may_make_several_calls_makes_them() {
    let reply = format!("{}{}", hermes(1), hermes(2));
    let (_, _, calls) = read(&reply, 7, OutputFormat::Tagged, false);
    assert_eq!(calls, [r#"{"n":1}"#, r#"{"n":2}"#]);
}

#[test]
fn a_second_call_that_is_not_finished_is_dropped() {
    for rest in [
        r#"<tool_call>{"name":"f","argu"#,
        "<tool_call>",
        "<|tool_call>call:f{n:",
        "<tool_c",
        "<|too",
    ] {
        let reply = format!("{}\n{rest}", hermes(1));
        one_call(OutputFormat::Tagged, &reply, "", "");
        let reply = format!("{}\nThen {rest}", hermes(1));
        one_call(OutputFormat::Tagged, &reply, "Then", "");
    }
    // Where several calls may come, it is text, as before.
    let reply = format!("{}\n<tool_call>{{", hermes(1));
    let (content, _, _) = read(&reply, 7, OutputFormat::Tagged, false);
    assert!(content.contains("<tool_call>{"), "{content:?}");
}

/// An unfinished call is no extra one when the reply has made none.
#[test]
fn an_unfinished_first_call_stays_text() {
    let reply = r#"<tool_call>{"name":"f","argu"#;
    let (content, _, calls) = read(reply, 7, OutputFormat::Tagged, true);
    assert_eq!((content.as_str(), calls.len()), (reply, 0));
}

#[test]
fn calls_after_reasoning_and_before_it_count_together() {
    let reply = format!("{}<think>why</think>{}ok", hermes(1), hermes(2));
    one_call(OutputFormat::Tagged, &reply, "ok", "why");
    let reply = format!("<think>why</think>{}{}", hermes(1), hermes(2));
    one_call(OutputFormat::Tagged, &reply, "", "why");
}

/// Mistral's markers, in the characters the stream reads them as.
fn mistral(n: u32) -> String {
    format!(
        "{}f{}{{\"n\":{n}}}",
        crate::Marker::ToolCalls.as_str(),
        crate::Marker::Args.as_str()
    )
}

const MISTRAL: OutputFormat = OutputFormat::Mistral { call_id: false };

#[test]
fn a_second_mistral_call_is_dropped_finished_or_not() {
    let calls = crate::Marker::ToolCalls.as_str();
    let args = crate::Marker::Args.as_str();
    one_call(MISTRAL, &format!("{}{}", mistral(1), mistral(2)), "", "");
    one_call(
        MISTRAL,
        &format!("{}{}then", mistral(1), mistral(2)),
        "then",
        "",
    );
    for rest in [
        format!("{calls}f"),
        format!("{calls}f{args}{{\"n\":"),
        format!("{calls}f{args}{{\"n\":{calls}f{args}{{\"n\":3}}"),
    ] {
        one_call(MISTRAL, &format!("{}{rest}", mistral(1)), "", "");
    }
}

#[test]
fn a_grammar_held_reply_keeps_its_first_call() {
    let one = |format: OutputFormat, reply: &str| {
        let (rest, calls) = format.parse_first_call(reply, &tools());
        let calls: Vec<String> = calls
            .into_iter()
            .map(|ToolCall { arguments, .. }| arguments.to_string())
            .collect();
        assert_eq!(calls, [r#"{"n":1}"#], "{reply:?}");
        assert_eq!(rest.trim(), "", "{reply:?}");
    };
    let tagged = OutputFormat::Tagged;
    one(tagged, &format!("{}\n{}", hermes(1), hermes(2)));
    one(tagged, &format!("{}\n<tool_call>{{\"name\":", hermes(1)));
    one(MISTRAL, &format!("{}{}", mistral(1), mistral(2)));
    let open = crate::Marker::ToolCalls.as_str();
    one(MISTRAL, &format!("{}{open}f", mistral(1)));
}

#[test]
fn prose_that_quotes_an_opener_before_the_call_stays() {
    for quoted in ["<|tool_call>", "<|too"] {
        let reply = format!("I use {quoted} here. {} Done.", hermes(1));
        let content = format!("I use {quoted} here. Done.");
        one_call(OutputFormat::Tagged, &reply, &content, "");
        let (rest, calls) = OutputFormat::Tagged.parse_first_call(&reply, &tools());
        assert_eq!(calls.len(), 1);
        assert!(rest.contains("here.") && rest.contains("Done."), "{rest:?}");
    }
}

#[test]
fn a_think_inside_a_cut_off_second_call_is_part_of_that_call() {
    let reply = format!(
        "{}<tool_call>{{\"name\":\"f\",\"arguments\":{{\"text\":\"a <think>x</think> secret args",
        hermes(1)
    );
    one_call(OutputFormat::Tagged, &reply, "", "");
    // The same held with the reply after its reasoning, as one stretch with a span in it.
    let reply = format!("<think>why</think>{reply}");
    one_call(OutputFormat::Tagged, &reply, "", "why");
}

#[test]
fn a_cut_off_second_call_after_the_reasoning_is_dropped() {
    for (rest, content) in [
        ("text <tool_c", "text "),
        (r#"<tool_call>{"name":"#, ""),
        (r#"{"name": "f", "argu"#, ""),
    ] {
        let reply = format!("{}<think>why</think>{rest}", hermes(1));
        one_call(OutputFormat::Tagged, &reply, content, "why");
    }
}

/// The text before a cut-off call ends the reply, so it takes no gap with it.
#[test]
fn the_text_before_a_cut_off_call_keeps_no_trailing_space() {
    let reply = format!("{} Sure. <tool_call>{{", hermes(1));
    one_call(OutputFormat::Tagged, &reply, "Sure.", "");
}

/// Only where the reply ends is the start of an opener a call cut off.
#[test]
fn a_start_of_an_opener_that_does_not_end_the_reply_stays() {
    let reply = format!("{} a <t<think>why</think>Done.", hermes(1));
    one_call(OutputFormat::Tagged, &reply, "a <tDone.", "why");
    let reply = format!("{} a <", hermes(1));
    one_call(OutputFormat::Tagged, &reply, "a <", "");
}

/// A block that closes and is no call is text, wherever it stands.
#[test]
fn a_block_that_is_no_call_stays_text() {
    let bad = "<tool_call>bad</tool_call>";
    let reply = format!("{} {bad} after", hermes(1));
    one_call(OutputFormat::Tagged, &reply, &format!("{bad} after"), "");
    let reply = format!("{bad}{}{}", hermes(1), hermes(2));
    one_call(OutputFormat::Tagged, &reply, bad, "");
    // What stands before a cut-off call loses the space that led to it.
    let reply = format!("{}<think>why</think>{bad} t <tool_call>{{", hermes(1));
    one_call(OutputFormat::Tagged, &reply, &format!("{bad} t"), "why");
}

/// An opener inside a whole bare call's string is the call's text, not a call that was started.
#[test]
fn a_bare_call_after_the_first_is_dropped_whole() {
    let bare = r#"{"name": "f", "parameters": {"t": "say <tool_call> now"}}"#;
    let reply = format!("{}<think>why</think>{bare}", hermes(1));
    one_call(OutputFormat::Tagged, &reply, "", "why");
}

/// A marker out of place in a call past the first leaves what follows it the call's text, until
/// a marker that starts something.
#[test]
fn a_stray_marker_in_a_later_mistral_call_shows_none_of_its_arguments() {
    let calls = crate::Marker::ToolCalls.as_str();
    let args = crate::Marker::Args.as_str();
    let think = crate::Marker::Think.as_str();
    let end = crate::Marker::ThinkEnd.as_str();
    for stray in [args, crate::Marker::CallId.as_str()] {
        let cut = format!("{}{calls}f{args}{{\"n\":{stray} 2}} tail", mistral(1));
        one_call(MISTRAL, &cut, "", "");
        let resumed = format!("{cut}{think}why{end}Done.");
        one_call(MISTRAL, &resumed, "Done.", "why");
    }
}

#[test]
fn a_call_with_an_xml_body_counts() {
    let xml =
        "<tool_call>\n<function=f>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>";
    let reply = format!("{xml}{}<tool_call>", hermes(2));
    one_call(OutputFormat::Tagged, &reply, "", "");
}

#[test]
fn log_probabilities_of_a_dropped_call_go_with_it() {
    let mut stream = ChatStream::new(Some(tools()), true, OutputFormat::Tagged).single_call(true);
    let mut entries = Vec::new();
    let mut on_delta = |delta| {
        if let Delta::Logprob(lp) = delta {
            entries.push(lp.text);
        }
    };
    let cut = r#"<tool_call>{"name":"#;
    for piece in ["Sure. ", &hermes(1), " Then ", &hermes(2), " Done. ", cut] {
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
    assert_eq!(entries, ["Sure. ", " Then ", " Done. "]);
}
