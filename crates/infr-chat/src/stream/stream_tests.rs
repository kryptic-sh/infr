use super::*;
use std::fmt::Write;

/// The tools the tests' replies call, declared when `on`.
fn test_tools(on: bool) -> Option<crate::ToolSchemas> {
    on.then(|| {
        crate::ToolSchemas::from_tools(&serde_json::json!([
            {"type": "function", "function": {"name": "f"}},
            {"type": "function", "function": {"name": "x"}},
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "run_bash"}},
            {"type": "function", "function": {"name": "write_file"}},
        ]))
    })
}

/// Feed `pieces` through a `ChatStream` and collect every emitted delta (streaming + finish).
fn run(pieces: &[&str], allow_tools: bool) -> (String, String, Vec<(String, String)>) {
    run_thinking(pieces, allow_tools, true)
}

/// [`run`] for a request with thinking `thinking`.
fn run_thinking(
    pieces: &[&str],
    allow_tools: bool,
    thinking: bool,
) -> (String, String, Vec<(String, String)>) {
    let mut out: Vec<Delta> = Vec::new();
    let mut s = ChatStream::new(
        test_tools(allow_tools),
        thinking,
        crate::OutputFormat::Tagged,
    );
    {
        let mut od = |d: Delta| out.push(d);
        for p in pieces {
            s.push(p, &mut od);
        }
    }
    s.finish(&mut |d: Delta| out.push(d));
    let (mut r, mut c, mut t) = (String::new(), String::new(), Vec::new());
    for d in &out {
        match d {
            Delta::Reasoning(x) => r.push_str(x),
            Delta::Content(x) => c.push_str(x),
            Delta::ToolCall { name, arguments } => t.push((name.clone(), arguments.clone())),
            Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
        }
    }
    (r, c, t)
}

/// The pieces after which the reply stands inside its reasoning, under each way it is marked.
#[test]
fn the_splitter_says_whether_a_reply_stands_in_its_reasoning() {
    let tagged = crate::OutputFormat::Tagged;
    let mistral = crate::OutputFormat::Mistral { call_id: false };
    for (format, pieces, want) in [
        (
            tagged,
            &["a", "<thi", "nk>", "b", "</thi", "nk>", "c"][..],
            &[false, false, true, true, true, false, false][..],
        ),
        (
            tagged,
            &["<|channel>thought", "b", "<channel|>", "c"],
            &[true, true, false, false],
        ),
        (
            mistral,
            &["a", "\u{FDD3}", "b", "\u{FDD4}", "c"],
            &[false, true, true, false, false],
        ),
    ] {
        let mut stream = ChatStream::new(None, true, format);
        let stood: Vec<bool> = pieces
            .iter()
            .map(|piece| {
                stream.push(piece, &mut |_| {});
                stream.in_reasoning()
            })
            .collect();
        assert_eq!(stood, want, "{pieces:?}");
    }
}

/// How much of the text so far may still open a reasoning block: with thinking off, only what
/// could open one at the reply's start.
#[test]
fn the_splitter_says_how_much_may_still_open_a_reasoning_block() {
    for (thinking, pieces, want) in [
        (true, &["\n", "<thi", "nk>", "b<th"][..], &[1, 5, 0, 0][..]),
        (false, &["\n", "<thi", "nk>"], &[1, 5, 0]),
        (true, &["a<thi", "s <", "think>"], &[4, 1, 0]),
        (false, &["a<thi"], &[0]),
        (true, &["<|chan", "nel>thought"], &[6, 0]),
        (true, &["<|chan", "ge <t"], &[6, 2]),
    ] {
        let mut stream = ChatStream::new(None, thinking, crate::OutputFormat::Tagged);
        let held: Vec<usize> = pieces
            .iter()
            .map(|piece| {
                stream.push(piece, &mut |_| {});
                stream.opening_len()
            })
            .collect();
        assert_eq!(held, want, "{pieces:?} thinking: {thinking}");
    }
}

#[test]
fn logprobs_ride_the_token_aligned_content_chunks() {
    fn lp(c: char) -> crate::TokenLogprob {
        crate::TokenLogprob {
            token: c as u32,
            text: c.to_string(),
            bytes: c.to_string().into_bytes(),
            logprob: -0.5,
            top: Vec::new(),
        }
    }
    let mut out: Vec<Delta> = Vec::new();
    let mut s = ChatStream::new(None, true, crate::OutputFormat::Tagged);
    for c in "abcdefghijklmnop".chars() {
        s.push_with_logprobs(&c.to_string(), vec![lp(c)], &mut |d| out.push(d));
    }
    s.finish(&mut |d| out.push(d));

    let mut queued: Vec<String> = Vec::new();
    let mut content = String::new();
    for d in out {
        match d {
            Delta::Logprob(lp) => queued.push(lp.text),
            Delta::Content(text) => {
                assert_eq!(
                    queued.len(),
                    text.chars().count(),
                    "chunk {text:?} has {queued:?}"
                );
                for (lp, c) in queued.drain(..).zip(text.chars()) {
                    assert_eq!(lp, c.to_string());
                }
                content.push_str(&text);
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(content, "abcdefghijklmnop");
    assert!(queued.is_empty());
}

/// Feed `(piece, token id)` pairs, one token per piece, and pair every content delta with the
/// entries emitted just ahead of it, as the server builds its chunks. An entry that is not
/// followed by content, or is left over at the end, fails the test.
fn content_chunks(pieces: &[(&str, u32)], allow_tools: bool) -> Vec<(String, Vec<u32>)> {
    let mut out: Vec<Delta> = Vec::new();
    let mut s = ChatStream::new(test_tools(allow_tools), true, crate::OutputFormat::Tagged);
    for &(piece, id) in pieces {
        let lp = crate::TokenLogprob {
            token: id,
            text: piece.to_owned(),
            bytes: piece.as_bytes().to_vec(),
            logprob: -1.0,
            top: Vec::new(),
        };
        s.push_with_logprobs(piece, vec![lp], &mut |d| out.push(d));
    }
    s.finish(&mut |d| out.push(d));
    let mut chunks = Vec::new();
    let mut queued = Vec::new();
    for d in out {
        match d {
            Delta::Logprob(lp) => queued.push(lp.token),
            Delta::Content(text) => chunks.push((text, std::mem::take(&mut queued))),
            other => assert!(queued.is_empty(), "{queued:?} rode {other:?}"),
        }
    }
    assert!(queued.is_empty(), "{queued:?} were left with no content");
    chunks
}

/// `logprobs.content` describes `content`: the reasoning, and the `<think>` markers around
/// it, are not the answer, so their tokens report nothing, and the answer's entries come in
/// order on the chunks that carry their text.
#[test]
fn logprobs_cover_the_answer_and_not_the_reasoning() {
    let chunks = content_chunks(
        &[
            ("<think>", 1),
            ("\nhmm", 2),
            ("</think>", 3),
            ("\n\nYes", 4),
            (", it", 5),
            (" is.", 6),
        ],
        false,
    );
    let ids: Vec<u32> = chunks.iter().flat_map(|c| c.1.clone()).collect();
    assert_eq!(ids, [4, 5, 6]);
    let text: String = chunks.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(text, "\n\nYes, it is.");
    for (text, ids) in &chunks {
        assert!(!ids.is_empty(), "{text:?} has no entries");
    }
}

/// Prose between and after parsed calls is content, and carries its tokens' entries: the
/// parser traces each byte it keeps back to the reply. The calls' tokens, and whitespace the
/// cut dropped, report nothing.
#[test]
fn prose_around_parsed_calls_keeps_its_entries() {
    const CALL: &str = "{\"name\": \"f\", \"arguments\": {}}";
    let chunks = content_chunks(
        &[
            ("A", 1),
            ("<tool_call>", 2),
            (CALL, 3),
            ("</tool_call>", 4),
            (" then", 5),
            ("<tool_call>", 6),
            (CALL, 7),
            ("</tool_call>", 8),
            (" done.", 9),
        ],
        true,
    );
    assert_eq!(
        chunks,
        [
            ("A".to_owned(), vec![1]),
            (" then done.".to_owned(), vec![5, 9])
        ]
    );

    // A call that opens the reply: the line break after it is cut, so its token reports
    // nothing; the text after it does.
    let chunks = content_chunks(
        &[
            ("<tool_call>", 1),
            (CALL, 2),
            ("</tool_call>", 3),
            ("\n", 4),
            ("Done", 5),
            (".", 6),
        ],
        true,
    );
    assert_eq!(chunks, [("Done.".to_owned(), vec![5, 6])]);
}

/// A group that runs from a held stretch through a whole `<think>…</think>` into later
/// content keeps its entry for that content, rather than being dropped with the stretch.
#[test]
fn a_group_past_a_settled_stretch_keeps_its_entry() {
    let chunks = content_chunks(
        &[
            ("Hi ", 1),
            ("<tool_call>", 2),
            ("{\"name\": \"f\", \"arguments\": {}}", 3),
            ("</tool_call><think>r</think>Done", 4),
        ],
        true,
    );
    assert_eq!(
        chunks,
        [("Hi ".to_owned(), vec![1]), ("Done".to_owned(), vec![4])]
    );
}

/// The entries of reasoning tokens are dropped as their reasoning goes out, so the queue
/// holds only what is still pending however long the reasoning runs.
#[test]
fn reasoning_entries_do_not_pile_up() {
    let lp = |id: u32, text: &str| crate::TokenLogprob {
        token: id,
        text: text.to_owned(),
        bytes: text.as_bytes().to_vec(),
        logprob: -1.0,
        top: Vec::new(),
    };
    let mut s = ChatStream::new(None, true, crate::OutputFormat::Tagged);
    let mut out = Vec::new();
    s.push_with_logprobs("<think>", vec![lp(0, "<think>")], &mut |d| out.push(d));
    let mut most = 0;
    for i in 1..=2000 {
        s.push_with_logprobs("word ", vec![lp(i, "word ")], &mut |d| out.push(d));
        most = most.max(s.queued_logprobs());
    }
    // The opener's group, and the few the reasoning's held-back tail still covers.
    assert!(most <= 5, "the queue reached {most}");
    s.push_with_logprobs("</think>", vec![lp(9000, "</think>")], &mut |d| out.push(d));
    s.push_with_logprobs("Answer", vec![lp(9001, "Answer")], &mut |d| out.push(d));
    s.finish(&mut |d| out.push(d));
    let ids: Vec<u32> = out
        .iter()
        .filter_map(|d| match d {
            Delta::Logprob(lp) => Some(lp.token),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [9001]);
}

/// A `</think>` with no opener before it, after content has streamed: no panic, and the
/// closer is text.
#[test]
fn a_stray_closer_after_streamed_content_does_not_panic() {
    let (r, c, _) = run(&["abcdefghijklmnopqrstuvwxyz", "</think>"], false);
    assert_eq!(r, "");
    assert_eq!(c, "abcdefghijklmnopqrstuvwxyz</think>");
}

/// The same reply pushed whole, a character at a time, and in uneven pieces gives the same
/// reasoning, content and calls, with and without logprob entries — stray closers included.
#[test]
fn output_does_not_depend_on_chunking() {
    let replies = [
        "abcdefghijklmnopqrstuvwxyz</think>",
        "abc</think>def",
        "x</think>y<think>r</think>z",
        "</think></think>a",
        "<think>r</think>a</think>b",
        "lead</think> <think>think</think>\n\nanswer",
        "Hi <tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call></think>done",
        "<think>why</think>\n\n{\"name\": \"f\", \"arguments\": {}}",
        THINK_IN_HERMES_ARGS,
        THINK_IN_PIPE_ARGS,
        THINK_IN_BARE_ARGS,
        "<think>plan</think><tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"<think>x</think>\"}}</tool_call>",
        "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"<think>x\"}}",
        "<|tool_call>call:f{a:<|\"|>b<tool_call|><think>y</think>",
    ];
    fn feed(pieces: &[&str], tools: bool, entries: bool) -> (String, String, String) {
        let mut out = Vec::new();
        let mut s = ChatStream::new(test_tools(tools), true, crate::OutputFormat::Tagged);
        for (i, p) in pieces.iter().enumerate() {
            let lps = if entries {
                vec![crate::TokenLogprob {
                    token: i as u32,
                    text: p.to_string(),
                    bytes: p.as_bytes().to_vec(),
                    logprob: -1.0,
                    top: Vec::new(),
                }]
            } else {
                Vec::new()
            };
            s.push_with_logprobs(p, lps, &mut |d| out.push(d));
        }
        s.finish(&mut |d| out.push(d));
        let (mut r, mut c, mut t) = (String::new(), String::new(), String::new());
        for d in out {
            match d {
                Delta::Reasoning(x) => r.push_str(&x),
                Delta::Content(x) => c.push_str(&x),
                Delta::ToolCall { name, arguments } => {
                    write!(t, "{name}{arguments};").expect("writing to a String cannot fail")
                }
                Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
            }
        }
        (r, c, t)
    }
    let mut rng = rngr::XorShift64::new(0x2545_F491_4F6C_DD1D);
    for reply in replies {
        let chars: Vec<(usize, char)> = reply.char_indices().collect();
        let bytewise: Vec<&str> = chars
            .iter()
            .map(|&(i, ch)| &reply[i..i + ch.len_utf8()])
            .collect();
        let mut uneven = Vec::new();
        let mut at = 0;
        while at < reply.len() {
            let mut end = (at + 1 + (rng.next_u64() % 7) as usize).min(reply.len());
            while !reply.is_char_boundary(end) {
                end += 1;
            }
            uneven.push(&reply[at..end]);
            at = end;
        }
        for tools in [false, true] {
            for entries in [false, true] {
                let whole = feed(&[reply], tools, entries);
                assert_eq!(
                    feed(&bytewise, tools, entries),
                    whole,
                    "{reply:?} char by char, tools {tools}, entries {entries}"
                );
                assert_eq!(
                    feed(&uneven, tools, entries),
                    whole,
                    "{reply:?} in {uneven:?}, tools {tools}, entries {entries}"
                );
            }
        }
    }
}

const THINK_IN_HERMES_ARGS: &str = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<think>x</think>\"}}</tool_call>";
const THINK_IN_XML_ARGS: &str = "<tool_call>\n<function=write_file>\n<parameter=content>\n<think>x</think>\n</parameter>\n</function>\n</tool_call>";
const THINK_IN_PIPE_ARGS: &str =
    "<|tool_call>call:write_file{content:<|\"|><think>x</think><|\"|>}<tool_call|>";
const THINK_IN_BARE_ARGS: &str =
    "{\"name\":\"write_file\",\"arguments\":{\"content\":\"<think>x</think>\"}}";

/// `reply` whole, a character at a time and cut in two at every character boundary: every way
/// the stream can be fed that matters to a marker.
fn every_split(reply: &str) -> Vec<Vec<&str>> {
    let mut all = vec![vec![reply]];
    all.push(
        reply
            .char_indices()
            .map(|(i, c)| &reply[i..i + c.len_utf8()])
            .collect(),
    );
    for at in reply.char_indices().map(|(i, _)| i).skip(1) {
        all.push(vec![&reply[..at], &reply[at..]]);
    }
    all
}

/// A `<think>` inside a tool call's arguments (a file being written that mentions the tag) is
/// argument text: the call fires with it intact and nothing becomes reasoning or content, in
/// every dialect and however the reply is cut. Real reasoning before or after the call still
/// is reasoning.
#[test]
fn a_think_inside_tool_call_arguments_stays_in_the_call() {
    for (call, content) in [
        (THINK_IN_HERMES_ARGS, "<think>x</think>"),
        (THINK_IN_XML_ARGS, "<think>x</think>"),
        (THINK_IN_PIPE_ARGS, "<think>x</think>"),
        (THINK_IN_BARE_ARGS, "<think>x</think>"),
    ] {
        for (head, tail, reasoning) in [
            ("", "", ""),
            ("<think>plan</think>", "", "plan"),
            ("", "<think>after</think>", "after"),
        ] {
            let reply = format!("{head}{call}{tail}");
            for pieces in every_split(&reply) {
                let (r, c, t) = run(&pieces, true);
                assert_eq!(r, reasoning, "{pieces:?}");
                assert_eq!(c, "", "{pieces:?}");
                assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
                assert_eq!(t[0].0, "write_file", "{pieces:?}");
                let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
                assert_eq!(args["content"].as_str().map(str::trim), Some(content));
            }
        }
    }
}

/// A pipe call whose string holds a closing marker and then a `<think>`: the call ends at the
/// closer outside the string, so the tag stays in its arguments.
#[test]
fn a_pipe_string_holding_a_closer_and_a_think_stays_in_the_call() {
    let reply =
        "<|tool_call>call:write_file{content:<|\"|><tool_call|><think>x</think><|\"|>}<tool_call|>";
    for pieces in every_split(reply) {
        let (r, c, t) = run(&pieces, true);
        assert_eq!((r.as_str(), c.as_str()), ("", ""), "{pieces:?}");
        assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
        let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
        assert_eq!(args["content"], "<tool_call|><think>x</think>");
    }
}

/// The accepted cost of waiting for a closer: a call cut off before it (by `max_tokens`) is no
/// call, and the `<think>` in its arguments is judged as an unclosed block always was, on the
/// final flush: it opens reasoning. A pipe block whose string never closes has no closer either,
/// and neither has the first object of a reply that never closes.
#[test]
fn a_think_in_a_call_cut_off_before_its_closer_is_reasoning() {
    let cut = THINK_IN_HERMES_ARGS.trim_end_matches("</tool_call>");
    let unclosed = "<|tool_call>call:f{a:<|\"|>b<tool_call|><think>y</think>";
    for (reply, r, c) in [
        (
            cut,
            "x",
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"\"}}",
        ),
        (unclosed, "y", "<|tool_call>call:f{a:<|\"|>b<tool_call|>"),
        // A leading object that never closes gates nothing either.
        ("{\"a\": <think>plan</think> b", "plan", "{\"a\":  b"),
    ] {
        for pieces in every_split(reply) {
            let (got_r, got_c, t) = run(&pieces, true);
            assert!(t.is_empty(), "{pieces:?}: {t:?}");
            assert_eq!((got_r.as_str(), got_c.as_str()), (r, c), "{pieces:?}");
        }
    }
}

/// With no tools offered no call is parsed, so a `<think>` in what looks like one is read as
/// ever: reasoning.
#[test]
fn a_think_in_arguments_is_reasoning_when_no_tools_are_offered() {
    let (r, c, t) = run(&[THINK_IN_HERMES_ARGS], false);
    assert_eq!(r, "x");
    assert!(t.is_empty());
    assert!(c.starts_with("<tool_call>"), "{c:?}");
}

/// The tool-call blocks are read once for all the reasoning spans of a text, so that a reply
/// of many spans takes time in its length.
#[test]
fn many_reasoning_spans_read_the_call_blocks_once() {
    let text = "<think>r</think> <tool_call>c</tool_call> ".repeat(100);
    let mut blocks = crate::tools::CallBlocks::new(&text);
    let found = spans_over(&mut blocks, &text, true)
        .iter()
        .filter(|s| matches!(s, Span::Reasoning(..)))
        .count();
    assert_eq!(found, 100);
    let searched = blocks.searched();
    // More than finding the first opener of each dialect takes: the blocks were walked here.
    assert!(searched > 3 * text.len() / 2, "not walked here: {searched}");
    assert!(searched <= 4 * text.len(), "{searched}");
}

/// Held stretches split on the same rule as the stream: a `<think>` in a closed block or in
/// the leading object is text, one in a block with no closer opens reasoning.
#[test]
fn reasoning_spans_skip_think_inside_tool_blocks() {
    fn spans(text: &str) -> Vec<(bool, String)> {
        reasoning_spans(text, true)
            .into_iter()
            .map(|s| match s {
                Span::Text(_, t) => (false, t.to_owned()),
                Span::Reasoning(_, r) => (true, r.to_owned()),
            })
            .collect()
    }
    let text = |t: &str| (false, t.to_owned());
    let reasoning = |r: &str| (true, r.to_owned());
    for call in [
        THINK_IN_HERMES_ARGS,
        THINK_IN_XML_ARGS,
        THINK_IN_PIPE_ARGS,
        THINK_IN_BARE_ARGS,
    ] {
        assert_eq!(spans(call), [text(call)], "{call:?}");
        let after = format!("{call} ok <think>r</think> done");
        assert_eq!(
            spans(&after),
            [text(&format!("{call} ok ")), reasoning("r"), text(" done")],
        );
    }
    // No closer: split from the opener on, as today.
    assert_eq!(
        spans("<tool_call>a<think>r</think>b"),
        [text("<tool_call>a"), reasoning("r"), text("b")]
    );
    // A string-aware pipe block, and one whose string never closes.
    let d = "<|\"|>";
    let held = format!("<|tool_call>call:f{{a:{d}<tool_call|>{d}}}<tool_call|>");
    assert_eq!(spans(&held), [text(&held)]);
    let broken = format!("<|tool_call>call:f{{a:{d}b<tool_call|><think>r</think>");
    assert_eq!(
        spans(&broken),
        [
            text(&format!("<|tool_call>call:f{{a:{d}b<tool_call|>")),
            reasoning("r"),
            text("")
        ]
    );
    // A leading object that never closes yields as it does without a gate: its first
    // `<think>` opens reasoning, even inside a block that closes.
    assert_eq!(
        spans("{\"a\":\"<tool_call>q<think>1</think></tool_call>"),
        [
            text("{\"a\":\"<tool_call>q"),
            reasoning("1"),
            text("</tool_call>")
        ]
    );
}

/// The fragments the generated replies are made of: object and string syntax, both tool
/// dialects' openers and closers, the string delimiter, the reasoning tags, whitespace and text.
const FRAGMENTS: [&str; 13] = [
    "{",
    "}",
    "\"",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call>",
    "<tool_call|>",
    "<|\"|>",
    "<think>",
    "</think>",
    "x",
    " ",
    "\n",
];

/// Call `f` with every sequence of `len` fragments, as its pieces and its text.
fn for_each_reply(len: usize, mut f: impl FnMut(&[&'static str], &str)) -> usize {
    let mut idx = vec![0usize; len];
    let mut count = 0;
    loop {
        let pieces: Vec<&str> = idx.iter().map(|&i| FRAGMENTS[i]).collect();
        f(&pieces, &pieces.concat());
        count += 1;
        let mut k = 0;
        loop {
            if k == len {
                return count;
            }
            idx[k] += 1;
            if idx[k] < FRAGMENTS.len() {
                break;
            }
            idx[k] = 0;
            k += 1;
        }
    }
}

/// Where each reasoning span of `reply` opens, by `reasoning_spans`.
fn span_openers(reply: &str, thinking: bool) -> Vec<usize> {
    let mut out = Vec::new();
    let mut spans = reasoning_spans(reply, thinking).into_iter().peekable();
    while let Some(span) = spans.next() {
        if let (Span::Text(at, t), Some(Span::Reasoning(_, _))) = (span, spans.peek()) {
            out.push(at + t.len());
        }
    }
    out
}

/// The stream's opener (`ThinkGate`, fed a push at a time) and a stretch's (`reasoning_spans`)
/// are one rule: on every generated reply they pick the same `<think>`, however the reply is
/// cut, and so does each later one, found as the stream goes on, by a gate started after the
/// last `</think>`. With no tools the gate is a plain search.
#[test]
fn the_gate_and_reasoning_spans_pick_the_same_think() {
    let tools = test_tools(true);
    let count = for_each_reply(5, |pieces, reply| {
        let streamed = {
            let mut gate = ThinkGate::new(true);
            let mut raw = String::new();
            for p in pieces {
                raw.push_str(p);
                gate.open(&raw, tools.as_ref(), false);
            }
            gate.open(&raw, tools.as_ref(), true)
        };
        let mut gates = Vec::new();
        let mut at = 0;
        while let Some(o) = ThinkGate::new(true).open(&reply[at..], tools.as_ref(), true) {
            gates.push(at + o);
            match reply[at + o..].find("</think>") {
                Some(c) => at += o + c + "</think>".len(),
                None => break,
            }
        }
        assert_eq!(streamed, gates.first().copied(), "{pieces:?}: streamed");
        assert_eq!(
            gates,
            span_openers(reply, true),
            "{pieces:?}: gate against spans"
        );
        assert_eq!(
            ThinkGate::new(true).open(reply, None, true),
            reply.find("<think>"),
            "{pieces:?}: no tools"
        );
        // Thinking off: only a reply's leading `<think>` opens, with or without tools, found
        // a push at a time or in the whole, and a stretch's spans agree.
        let rest = reply.trim_start_matches([' ', '\n', '\t', '\r']);
        let leading = rest
            .starts_with("<think>")
            .then(|| reply.len() - rest.len());
        for tools in [tools.as_ref(), None] {
            let mut gate = ThinkGate::new(false);
            let mut raw = String::new();
            for p in pieces {
                raw.push_str(p);
                gate.open(&raw, tools, false);
            }
            assert_eq!(gate.open(&raw, tools, true), leading, "{pieces:?}: off");
            assert_eq!(
                ThinkGate::new(false).open(reply, tools, true),
                leading,
                "{pieces:?}: off, whole"
            );
        }
        assert_eq!(
            span_openers(reply, false),
            leading.into_iter().collect::<Vec<_>>(),
            "{pieces:?}: off, spans"
        );
    });
    assert_eq!(count, FRAGMENTS.len().pow(5));
}

/// Through `ChatStream` itself, on a sample of the generated replies: the whole reply and the
/// reply a character at a time give the same reasoning, content and calls, with and without
/// tools; with no tools the reasoning is the first `<think>` block; with tools it is what
/// `reasoning_spans` finds in the whole reply. That model holds where the stream and the spans
/// look at the same text: the stream reads only the first `<think>` of a reply's plain
/// content as a reasoning opener (a later one is content, outside a held stretch), so replies
/// with several are left to the opener test above.
#[test]
fn chat_stream_agrees_with_reasoning_spans_on_generated_replies() {
    let (mut checked, mut with_reasoning) = (0usize, 0usize);
    let mut n = 0usize;
    for_each_reply(5, |_, reply| {
        n += 1;
        if !n.is_multiple_of(11) {
            return;
        }
        let chars: Vec<&str> = reply
            .char_indices()
            .map(|(i, c)| &reply[i..i + c.len_utf8()])
            .collect();
        for tools in [false, true] {
            let whole = run(&[reply], tools);
            assert_eq!(whole, run(&chars, tools), "{reply:?}, tools {tools}");
        }
        // Thinking off: chunking changes nothing; the reasoning is the reply's leading
        // `<think>` block, and what `reasoning_spans` finds in it, with or without tools.
        for tools in [false, true] {
            let whole = run_thinking(&[reply], tools, false);
            assert_eq!(
                whole,
                run_thinking(&chars, tools, false),
                "{reply:?}, tools {tools}, thinking off"
            );
            let want: String = reasoning_spans(reply, false)
                .into_iter()
                .filter_map(|s| match s {
                    Span::Reasoning(_, r) => Some(r),
                    Span::Text(..) => None,
                })
                .collect();
            assert_eq!(whole.0, want, "{reply:?}, tools {tools}, thinking off");
        }
        let (got, _, _) = run(&[reply], false);
        let want = reply.find("<think>").map_or("", |o| {
            let rest = &reply[o + "<think>".len()..];
            &rest[..rest.find("</think>").unwrap_or(rest.len())]
        });
        assert_eq!(got, want, "{reply:?}, no tools");
        if reply.matches("<think>").count() <= 1 {
            let (got, _, _) = run(&[reply], true);
            let want: String = reasoning_spans(reply, true)
                .into_iter()
                .filter_map(|s| match s {
                    Span::Reasoning(_, r) => Some(r),
                    Span::Text(..) => None,
                })
                .collect();
            assert_eq!(got, want, "{reply:?}, tools");
            checked += 1;
            with_reasoning += usize::from(!want.is_empty());
        }
    });
    assert!(checked > 20_000, "{checked}");
    assert!(with_reasoning > 1_000, "{with_reasoning}");
}

/// A held stretch that turns out to hold no call goes out verbatim with its tokens' entries;
/// a parsed call's tokens are not content and report nothing.
#[test]
fn logprobs_follow_settled_text_and_skip_parsed_calls() {
    let chunks = content_chunks(&[("Hi ", 1), ("<tool_call>", 2), ("oops", 3)], true);
    let ids: Vec<u32> = chunks.iter().flat_map(|c| c.1.clone()).collect();
    assert_eq!(ids, [1, 2, 3]);
    let text: String = chunks.iter().map(|c| c.0.as_str()).collect();
    assert_eq!(text, "Hi <tool_call>oops");

    let chunks = content_chunks(
        &[
            ("Sure", 1),
            ("<tool_call>", 2),
            ("{\"name\": \"f\", \"arguments\": {}}", 3),
            ("</tool_call>", 4),
        ],
        true,
    );
    assert_eq!(chunks, [("Sure".to_owned(), vec![1])]);
}

#[test]
fn streams_channel_thought_then_final() {
    // E2B/gpt-oss channel format: reasoning after the thought marker, content after the
    // final-answer marker — streamed as Reasoning/Content like the <think> form.
    let (r, c, t) = run(
        &[
            "<|channel>th",
            "ought\nreaso",
            "ning<chan",
            "nel|>the answer",
        ],
        false,
    );
    assert_eq!(r.trim(), "reasoning");
    assert_eq!(c.trim(), "the answer");
    assert!(t.is_empty());
}

#[test]
fn prefilled_think_via_injected_opener() {
    // Template-prefilled thinking (Qwen3.5): the caller injects "<think>" before the model's
    // mid-reasoning output; the splitter then treats the head as Reasoning.
    let (r, c, t) = run(&["<think>", "reasoning here", "</think>", "answer"], false);
    assert_eq!(r.trim(), "reasoning here");
    assert_eq!(c.trim(), "answer");
    assert!(t.is_empty());
}

#[test]
fn streams_think_then_content() {
    let (r, c, t) = run(
        &["<think>", "reason", "ing", "</think>", "the ", "answer"],
        true,
    );
    assert_eq!(r.trim(), "reasoning");
    assert_eq!(c.trim(), "the answer");
    assert!(t.is_empty());
}

#[test]
fn plain_content_no_think() {
    let (r, c, _) = run(&["hello ", "world, this is a longer reply"], true);
    assert!(r.trim().is_empty());
    assert_eq!(c.trim(), "hello world, this is a longer reply");
}

#[test]
fn tool_call_buffered_and_parsed() {
    let (r, _c, t) = run(
        &[
            "<think>plan</think>",
            "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
        ],
        true,
    );
    assert_eq!(r.trim(), "plan");
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].0, "run_bash");
    assert!(t[0].1.contains("ls"));
}

#[test]
fn tool_choice_none_keeps_tool_text_as_content() {
    // allow_tools=false → a <tool_call> block is NOT extracted; it stays content.
    let (_r, c, t) = run(&["<tool_call>{\"name\":\"x\"}</tool_call>"], false);
    assert!(t.is_empty());
    assert!(c.contains("tool_call"));
}

#[test]
fn pipe_form_tool_call_not_streamed_as_content() {
    // gemma4/E2B/DG pipe form has no `<tool_call>` substring — it must still gate content
    // and fire exactly once as a ToolCall (not leak as Content AND duplicate).
    let (_r, c, t) = run(
        &[
            "<|tool_",
            "call>call:get_weather{city:<|\"|>Par",
            "is<|\"|>}",
            "<tool_call|>",
        ],
        true,
    );
    assert!(
        !c.contains("tool_call") && !c.contains("get_weather"),
        "pipe markup leaked as content: {c:?}"
    );
    assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
    assert_eq!(t[0].0, "get_weather");
}

#[test]
fn bare_json_tool_call_not_streamed_as_content() {
    // Llama-3 bare-JSON form: the whole body is one JSON object — no markers at all.
    let (_r, c, t) = run(
        &[
            "{\"name\": \"get_weather\", ",
            "\"parameters\": {\"city\": \"Paris\"}}",
        ],
        true,
    );
    assert!(c.trim().is_empty(), "bare json leaked as content: {c:?}");
    assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
    assert_eq!(t[0].0, "get_weather");
}

/// A JSON answer with a `name` field is an answer, not a call to a tool of that name: it
/// streams as content, whole and one character at a time, while a call to a declared tool
/// still fires.
#[test]
fn a_json_answer_with_a_name_field_streams_as_content() {
    let answer = "{\"name\": \"Alice\", \"age\": 30}";
    let chars: Vec<String> = answer.chars().map(String::from).collect();
    let by_char: Vec<&str> = chars.iter().map(String::as_str).collect();
    for pieces in [vec![answer], by_char] {
        let (r, c, t) = run(&pieces, true);
        assert!(t.is_empty(), "a JSON answer became a call: {t:?}");
        assert_eq!((r.as_str(), c.as_str()), ("", answer));
    }
    let (_, c, t) = run(&["{\"name\": \"get_weather\", \"parameters\": {}}"], true);
    assert_eq!((c.as_str(), t.len()), ("", 1));
}

#[test]
fn content_with_stray_brace_not_swallowed() {
    // Ordinary prose that merely contains a brace mid-text must NOT be treated as a call.
    let (_r, c, t) = run(
        &[
            "The config is {",
            "\"a\": 1} and that is the whole story here, nothing more.",
        ],
        true,
    );
    assert!(t.is_empty(), "stray brace misparsed as tool call: {t:?}");
    assert!(c.contains("The config is"), "content lost: {c:?}");
    assert!(c.contains("whole story"), "content truncated: {c:?}");
}

/// A `<tool_call>` mentioned inside the reasoning must not hide the real call that follows in
/// the content: the real one is buffered (not streamed as raw markup) and fires exactly once.
#[test]
fn tool_marker_in_reasoning_does_not_hide_the_real_call() {
    let call =
        "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";
    for pipe in [false, true] {
        let (mention, real) = if pipe {
            (
                "I could emit <|tool_call> here",
                "<|tool_call>call:run_bash{command:<|\"|>ls<|\"|>}<tool_call|>",
            )
        } else {
            ("I could emit <tool_call> here", call)
        };
        let pieces = ["<think>", mention, "</think>", "Sure. ", real];
        let (_r, c, t) = run(&pieces, true);
        assert!(
            !c.contains("run_bash"),
            "the call streamed as content: {c:?}"
        );
        assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
        assert_eq!(t[0].0, "run_bash");
    }
}

/// A call quoted inside a channel-format thought block is reasoning, not a call: the stream
/// never treats it as one, and `finish` must not either.
#[test]
fn tool_call_in_channel_reasoning_is_not_a_call() {
    let (r, c, t) = run(
        &[
            "<|channel>thought\nmaybe <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}",
            "<tool_call|> but no<channel|>It is sunny.",
        ],
        true,
    );
    assert!(r.contains("maybe"), "reasoning lost: {r:?}");
    assert_eq!(c.trim(), "It is sunny.");
    assert!(t.is_empty(), "a call quoted in the reasoning fired: {t:?}");
}

/// A `<think>`-format reply whose content merely mentions a channel marker is still a
/// `<think>`-format reply: the call streaming held back must fire at `finish`, not vanish into
/// an empty channel-format body.
#[test]
fn a_quoted_channel_marker_does_not_switch_formats() {
    let (_r, c, t) = run(
        &[
            "<think>plan</think>",
            "The <|channel> marker is how E2B splits. ",
            "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
        ],
        true,
    );
    assert!(c.contains("<|channel> marker"), "content lost: {c:?}");
    assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
    assert_eq!(t[0].0, "run_bash");
}

/// With tools on, a reply opening with a JSON object that is not a call streams once the
/// object closes, instead of arriving as one chunk at `finish`. Braces and an escaped quote
/// inside a string do not end the object early.
#[test]
fn a_leading_json_answer_streams_before_finish() {
    let pieces = [
        "{\"a\": [1, ",
        "2], \"b\": \"x} \\\"q\\\" {\"}",
        " and the prose after it keeps coming",
        " for a while longer.",
    ];
    let mut s = ChatStream::new(test_tools(true), true, crate::OutputFormat::Tagged);
    let mut streamed = String::new();
    for p in pieces {
        s.push(p, &mut |d| {
            if let Delta::Content(x) = d {
                streamed.push_str(&x)
            }
        });
    }
    assert!(
        streamed.starts_with("{\"a\": [1, 2], \"b\": \"x} \\\"q\\\" {\"}"),
        "the object was not streamed before finish: {streamed:?}"
    );
    let (_r, c, t) = run(&pieces, true);
    assert!(t.is_empty(), "a plain object fired as a call: {t:?}");
    assert_eq!(c, pieces.concat());
}

/// Content before a `<think>` that does not open the reply streams, in order, and does not
/// shift the content after `</think>`.
#[test]
fn content_before_a_late_think_is_streamed() {
    let pieces = [
        "Sure, let me check. ",
        "<think>",
        "plan",
        "</think>",
        "It is 4.",
    ];
    let mut out = Vec::new();
    let mut s = ChatStream::new(None, true, crate::OutputFormat::Tagged);
    for p in pieces {
        s.push(p, &mut |d| out.push(d));
    }
    s.finish(&mut |d| out.push(d));
    let lead = out
        .iter()
        .position(|d| matches!(d, Delta::Content(x) if x.contains("check.")));
    let think = out.iter().position(|d| matches!(d, Delta::Reasoning(_)));
    assert!(
        lead < think && lead.is_some(),
        "lead missing or late: {out:?}"
    );
    let (r, c, _) = run(&pieces, false);
    assert_eq!(r, "plan");
    assert_eq!(c, "Sure, let me check. It is 4.");
}

/// Every way to cut `reply` in two, plus the reply whole and a character at a time, run with
/// thinking `thinking`: all must give the one result, which is returned.
fn run_every_split(
    reply: &str,
    tools: bool,
    thinking: bool,
) -> (String, String, Vec<(String, String)>) {
    let whole = run_thinking(&[reply], tools, thinking);
    for at in reply.char_indices().map(|(i, _)| i) {
        let pieces = [&reply[..at], &reply[at..]];
        assert_eq!(
            whole,
            run_thinking(&pieces, tools, thinking),
            "{reply:?} at {at}"
        );
    }
    let chars: Vec<&str> = reply
        .char_indices()
        .map(|(i, c)| &reply[i..i + c.len_utf8()])
        .collect();
    assert_eq!(
        whole,
        run_thinking(&chars, tools, thinking),
        "{reply:?} by char"
    );
    whole
}

/// With thinking off the template closed the reasoning block, so a `<think>` that comes after
/// content has started is prose: it and what follows stay content, whole, at every split,
/// with and without tools.
#[test]
fn a_late_think_with_thinking_off_stays_content() {
    for reply in [
        "Wrap it in <think>plan</think> tags.",
        "Wrap it in <think> and the rest is yours",
        "Done.</think>",
        "{\"a\":1}<think>b</think>c",
    ] {
        for tools in [false, true] {
            let (r, c, t) = run_every_split(reply, tools, false);
            assert_eq!(
                (r.as_str(), c.as_str()),
                ("", reply),
                "{reply:?}, tools {tools}"
            );
            assert!(t.is_empty(), "{reply:?}");
        }
    }
    // A call's lead-in and what follows the call: still no reasoning.
    let call = "Sure <tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call> <think>b</think>";
    let (r, c, t) = run_every_split(call, true, false);
    assert_eq!(r, "");
    assert_eq!(t.len(), 1);
    assert!(c.contains("<think>b</think>"), "{c:?}");
}

/// With thinking on the same replies keep their late reasoning, as before.
#[test]
fn a_late_think_with_thinking_on_is_reasoning() {
    for tools in [false, true] {
        let reply = "Wrap it in <think>plan</think> tags.";
        let (r, c, _) = run_every_split(reply, tools, true);
        assert_eq!((r.as_str(), c.as_str()), ("plan", "Wrap it in  tags."));
    }
}

/// A `<think>` the reply opens with is the reasoning either way, after whitespace too; the one
/// after its `</think>` is content with thinking off.
#[test]
fn a_leading_think_opens_reasoning_with_thinking_off_too() {
    for tools in [false, true] {
        for (reply, content) in [
            ("<think>plan</think>It is 4.", "It is 4."),
            ("\n <think>plan</think>It is 4.", "\n It is 4."),
        ] {
            for thinking in [false, true] {
                let (r, c, _) = run_every_split(reply, tools, thinking);
                assert_eq!((r.as_str(), c.as_str()), ("plan", content), "{reply:?}");
            }
        }
        let reply = "<think>a</think>x<think>b</think>y";
        let (r, c, _) = run_every_split(reply, tools, false);
        assert_eq!((r.as_str(), c.as_str()), ("a", "x<think>b</think>y"));
    }
}

/// A lead-in held at a tool-call opener before a `<think>` (a leading `{`, a `<tool_call>`)
/// that turns out not to be a call is emitted at `finish`, ahead of the content after the
/// reasoning, instead of vanishing.
#[test]
fn a_held_lead_in_that_is_no_call_is_emitted_in_order() {
    for (pieces, want) in [
        (
            &[
                "{not a call} so ",
                "<think>",
                "plan",
                "</think>",
                "an answer long enough to stream",
            ][..],
            "{not a call} so an answer long enough to stream",
        ),
        (
            &[
                "Hi <tool_call>oops ",
                "<think>",
                "plan",
                "</think>",
                "done, and more after that",
            ][..],
            "Hi <tool_call>oops done, and more after that",
        ),
    ] {
        let (r, c, t) = run(pieces, true);
        assert_eq!(r, "plan");
        assert!(t.is_empty(), "no call was made: {t:?}");
        assert_eq!(c, want);
    }
}

/// A call after the reasoning is judged on the content after `</think>` alone, the region
/// streaming held: the lead-in before `<think>` does not stop it from firing.
#[test]
fn a_call_after_reasoning_fires_despite_a_lead_in() {
    let (_r, c, t) = run(
        &[
            "Sure. ",
            "<think>",
            "plan",
            "</think>",
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
        ],
        true,
    );
    assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
    assert_eq!(t[0].0, "get_weather");
    assert_eq!(c, "Sure. ");
}

/// A held tool-call marker whose body is not a call is shown as content, not dropped.
#[test]
fn a_marker_that_holds_no_call_is_emitted_as_content() {
    let (_r, c, t) = run(&["Here: ", "<tool_call>not json</tool_call>"], true);
    assert!(t.is_empty(), "{t:?}");
    assert_eq!(c, "Here: <tool_call>not json</tool_call>");
}

/// A `<think>` span after a call in the held stretch is reasoning: it must not reach the
/// content.
#[test]
fn reasoning_after_a_held_call_is_not_content() {
    let (r, c, t) = run(
        &[
            "<think>plan</think>",
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
            "<think>second thoughts</think>",
            "Done after the call.",
        ],
        true,
    );
    assert_eq!(t.len(), 1, "{t:?}");
    assert!(!c.contains("think") && !c.contains("second"), "{c:?}");
    assert!(c.contains("Done after the call."), "{c:?}");
    assert!(r.contains("second thoughts"), "{r:?}");
}

/// A `<tool_call>` block that does not parse is shown as content whether or not a valid
/// call sits beside it.
#[test]
fn an_unparseable_block_beside_a_call_is_shown() {
    let (_r, c, t) = run(
        &[
            "Here: ",
            "<tool_call>not json</tool_call> and ",
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
        ],
        true,
    );
    assert_eq!(t.len(), 1, "{t:?}");
    assert!(c.contains("<tool_call>not json</tool_call>"), "{c:?}");
}

/// Prose after a removed call keeps the whitespace that separated it from the prose before.
#[test]
fn prose_around_a_removed_call_is_not_glued() {
    let (_r, c, t) = run(
        &[
            "Sure.",
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
            " More text after it.",
        ],
        true,
    );
    assert_eq!(t.len(), 1, "{t:?}");
    assert_eq!(c, "Sure. More text after it.");
}

/// Every delta, in emission order (streaming + finish).
fn deltas(pieces: &[&str]) -> Vec<Delta> {
    let mut out = Vec::new();
    let mut s = ChatStream::new(test_tools(true), true, crate::OutputFormat::Tagged);
    for p in pieces {
        s.push(p, &mut |d| out.push(d));
    }
    s.finish(&mut |d| out.push(d));
    out
}

fn first_at(out: &[Delta], pred: impl Fn(&Delta) -> bool) -> usize {
    out.iter()
        .position(pred)
        .unwrap_or_else(|| panic!("no such delta in {out:?}"))
}

/// A held stretch is settled in the order it was written: the content before a `<think>` in
/// it, then that reasoning, then the content after it.
#[test]
fn a_held_stretch_settles_in_textual_order() {
    let out = deltas(&[
        "<think>plan</think>",
        "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call> Before.",
        "<think>second</think>",
        " After.",
    ]);
    let before = first_at(
        &out,
        |d| matches!(d, Delta::Content(x) if x.contains("Before")),
    );
    let mid = first_at(
        &out,
        |d| matches!(d, Delta::Reasoning(x) if x.contains("second")),
    );
    let after = first_at(
        &out,
        |d| matches!(d, Delta::Content(x) if x.contains("After")),
    );
    assert!(before < mid && mid < after, "{out:?}");
}

/// A lead-in held at an opener before `<think>` reaches the reader before the reasoning that
/// follows it, not at `finish` after it.
#[test]
fn a_held_lead_in_arrives_before_the_reasoning_after_it() {
    let out = deltas(&["Hi <tool_call>oops ", "<think>", "plan", "</think>", "done"]);
    let lead = first_at(
        &out,
        |d| matches!(d, Delta::Content(x) if x.contains("oops")),
    );
    let think = first_at(&out, |d| matches!(d, Delta::Reasoning(_)));
    assert!(lead < think, "{out:?}");
}

/// Whitespace that only separated a removed call from its neighbours is not shown, and a gap
/// that keeps two words apart is.
#[test]
fn whitespace_left_by_a_removed_call_is_dropped() {
    const CALL: &str = "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>";
    for (pieces, want) in [
        (vec![CALL, "\n\nI'll check."], "I'll check."),
        (vec!["A ", CALL, " B"], "A B"),
        (vec!["A ", CALL, " and ", CALL, " B"], "A and B"),
        (vec!["I'll check.\n", CALL, "\n"], "I'll check.\n"),
    ] {
        let (_r, c, t) = run(&pieces, true);
        assert!(!t.is_empty(), "{pieces:?}: no call fired");
        assert_eq!(c, want, "{pieces:?}");
    }
}

const GOOD_CALL: &str = "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>";

/// A removed call's gap is judged against what the reader was actually shown — `"Hi "` here,
/// not the held call markup that followed it in the raw text.
#[test]
fn a_cut_gap_is_judged_against_the_shown_text() {
    let lead = format!("Hi {GOOD_CALL}");
    let main = format!("{GOOD_CALL} Done.");
    let (_r, c, t) = run(&[&lead, "<think>p</think>", &main], true);
    assert_eq!(t.len(), 2, "{t:?}");
    assert_eq!(c, "Hi Done.");
}

/// Whitespace is trimmed only where a call was cut out: a span after a `</think>` keeps its
/// leading line breaks, though a call later in it was removed.
#[test]
fn a_span_after_reasoning_keeps_its_line_breaks() {
    let first = format!("{GOOD_CALL}Before.\n");
    let last = format!("\n\nAfter {GOOD_CALL}");
    let (_r, c, _t) = run(
        &["<think>p</think>", &first, "<think>t</think>", &last],
        true,
    );
    assert_eq!(c, "Before.\n\n\nAfter");
}

/// A lead-in's last words keep the space before the content after the reasoning: only a
/// call's own cut is trimmed, and the lead-in does not end the reply.
#[test]
fn a_lead_in_keeps_the_space_before_later_content() {
    let lead = format!("Hi {GOOD_CALL} now ");
    let (_r, c, _t) = run(&[&lead, "<think>p</think>", "Done."], true);
    assert_eq!(c, "Hi now Done.");
}

/// Only the stretch's LAST text span ends the reply: a span that closes with a call before
/// reasoning keeps its trailing gap, so the text after the reasoning is not glued to it.
#[test]
fn only_the_last_span_of_a_stretch_loses_its_trailing_gap() {
    let held = format!("{GOOD_CALL}X {GOOD_CALL}<think>r</think>Y");
    let (r, c, t) = run(&["<think>p</think>", &held], true);
    assert_eq!(t.len(), 2, "{t:?}");
    assert_eq!(r, "pr");
    assert_eq!(c, "X Y");
}

/// With tools allowed and no call parsed, the content is the reply's text byte for byte,
/// whitespace included.
#[test]
fn a_reply_with_no_parsed_call_is_byte_identical() {
    for pieces in [
        &["Here:  ", "<tool_call>not json</tool_call>", "\n\n  "][..],
        &["{not a call}  \n", "<think>p</think>", "  ok  "][..],
        &["Hi <tool_call>oops\n\n", "<think>p</think>", "\n done"][..],
    ] {
        let want: String = pieces
            .iter()
            .map(|p| {
                p.split("<think>").next().unwrap_or_default().to_owned()
                    + p.split("</think>").nth(1).unwrap_or_default()
            })
            .collect();
        let (_r, c, t) = run(pieces, true);
        assert!(t.is_empty(), "{t:?}");
        assert_eq!(c, want, "{pieces:?}");
    }
}

/// A Hermes call followed by a pipe-format call: both fire and neither is shown.
#[test]
fn mixed_dialect_calls_all_fire() {
    let (_r, c, t) = run(
        &[
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
            "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        ],
        true,
    );
    let names: Vec<&str> = t.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["run_bash", "get_weather"]);
    assert!(!c.contains("tool_call"), "{c:?}");
}

/// A pipe call whose strings hold `"`, a backslash sequence and the closing marker fires once
/// with the raw text, split at every byte and fed char by char (the parser is llama.cpp's
/// `gemma4-string` rule, see `tools::tests::gemma_string_cases`).
#[test]
fn a_gemma_string_survives_every_split() {
    let text = "Hi <|tool_call>call:bash{command:<|\"|>echo \"hi\" > C:\\new<tool_call|><|\"|>,e:<|\"|><|\"|>}<tool_call|>";
    let want = serde_json::json!({"command": "echo \"hi\" > C:\\new<tool_call|>", "e": ""});
    let check = |pieces: &[&str]| {
        let (_r, c, t) = run(pieces, true);
        assert_eq!(c.trim(), "Hi", "{pieces:?}");
        assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
        assert_eq!(t[0].0, "bash");
        let got: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
        assert_eq!(got, want, "{pieces:?}");
    };
    for at in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
        check(&[&text[..at], &text[at..]]);
    }
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    check(&pieces);
}

/// A `<|"|>` string beside a JSON-quoted one in the same call, at every split. This pins
/// infr's own leniency: llama.cpp's `gemma4-value` has no JSON-quoted string and rejects it.
#[test]
fn a_gemma_string_beside_a_json_quoted_one_survives_every_split() {
    let text = "<|tool_call>call:w{a:<|\"|>x\"z<|\"|>,b:\"y\"}<tool_call|>";
    let want = serde_json::json!({"a": "x\"z", "b": "y"});
    let check = |pieces: &[&str]| {
        let (_r, c, t) = run(pieces, true);
        assert_eq!(c, "", "{pieces:?}");
        assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
        let got: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
        assert_eq!(got, want, "{pieces:?}");
    };
    for at in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
        check(&[&text[..at], &text[at..]]);
    }
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    check(&pieces);
}

/// Quoted channel markers in prose survive both before AND after a parsed tool call in a
/// non-channel reply.
#[test]
fn quoted_channel_markers_survive_beside_a_parsed_call() {
    let (_r, c, t) = run(
        &[
            "<think>plan</think>",
            "Before <|channel> ",
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
            " and after <|channel> and <channel|>.",
        ],
        true,
    );
    assert_eq!(t.len(), 1, "{t:?}");
    assert_eq!(c, "Before <|channel> and after <|channel> and <channel|>.");
}

/// A closed leading JSON answer that quotes `<tool_call>`, `<|tool_call>`, and `<think>`
/// streams as content with no spurious reasoning split, and a real call *after* the closed
/// object still fires.
#[test]
fn a_leading_json_answer_quoting_tool_and_think_stays_content() {
    for reply in [
        r#"{"note":"<tool_call>","x":"<think>"}"#,
        r#"{"note":"<|tool_call>","x":"<think>"}"#,
        "{<tool_call><think>}{",
        "  {\"note\":\"<tool_call>\",\"x\":\"<think>\"}",
    ] {
        for pieces in every_split(reply) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!((r.as_str(), c.as_str()), ("", reply), "{pieces:?}");
            assert!(t.is_empty(), "{pieces:?}: {t:?}");
        }
    }
    // A real tool call after the closed leading JSON object still fires.
    let reply =
        "{\"note\":\"<tool_call>\"}\n<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
    for pieces in every_split(reply) {
        let (r, c, t) = run(&pieces, true);
        assert_eq!(r, "", "{pieces:?}");
        assert_eq!(c, "{\"note\":\"<tool_call>\"}\n", "{pieces:?}");
        assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
        assert_eq!(t[0].0, "f", "{pieces:?}");
    }
    // A bare-JSON tool call whose own argument string quotes `<tool_call>` still fires.
    let bare = r#"{"name":"write_file","arguments":{"content":"<tool_call>"}}"#;
    for pieces in every_split(bare) {
        let (r, c, t) = run(&pieces, true);
        assert_eq!((r.as_str(), c.as_str()), ("", ""), "{pieces:?}");
        assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
        assert_eq!(t[0].0, "write_file", "{pieces:?}");
        let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
        assert_eq!(args["content"], "<tool_call>");
    }
}

/// An unclosed leading JSON object that quotes a tool opener does not start a held stretch
/// mid-object: it stays content (with no spurious tool call or extra reasoning split).
#[test]
fn an_unclosed_leading_json_object_quoting_tool_opener_ignores_it() {
    // Complete `<tool_call>` inside an unclosed leading `{`: stays content, never fires.
    let unclosed_call = "{\"a\":\"<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>\"";
    for pieces in every_split(unclosed_call) {
        let (r, c, t) = run(&pieces, true);
        assert_eq!((r.as_str(), c.as_str()), ("", unclosed_call), "{pieces:?}");
        assert!(t.is_empty(), "{pieces:?}: {t:?}");
    }
    // After a leading `<think>`, an unclosed leading `{` quoting `<tool_call>` and `<think>`
    // stays plain content (no spurious held-stretch reasoning split).
    let after_think = "<think>plan</think>{\"a\":\"<tool_call><think>not_reasoning</think>\"";
    for pieces in every_split(after_think) {
        let (r, c, t) = run(&pieces, true);
        assert_eq!(r, "plan", "{pieces:?}");
        assert_eq!(
            c, "{\"a\":\"<tool_call><think>not_reasoning</think>\"",
            "{pieces:?}"
        );
        assert!(t.is_empty(), "{pieces:?}: {t:?}");
    }
}

#[test]
fn leading_brace_non_call_survives_as_content() {
    // A leading `{` that is NOT a valid bare-JSON call must be flushed as content, not dropped.
    let (_r, c, t) = run(
        &["{not json here, just prose that opens with a brace}"],
        true,
    );
    assert!(t.is_empty(), "non-call misparsed: {t:?}");
    assert!(c.contains("not json here"), "content dropped: {c:?}");
}

/// The reasoning's tokens of a reply streamed one token a piece, with `skip` bytes opened by the
/// prompt ahead of them.
fn counted(tokens: &[&str], format: crate::OutputFormat, skip: bool) -> usize {
    counted_past(tokens, 0, format, skip, true)
}

/// [`counted`] of a reply with `cut` more tokens whose text was never pushed.
fn counted_past(
    tokens: &[&str],
    cut: usize,
    format: crate::OutputFormat,
    skip: bool,
    tools: bool,
) -> usize {
    let mut stream = ChatStream::new(test_tools(tools), true, format);
    let mut on_delta = |_| {};
    let opened = if skip { "<think>" } else { "" };
    stream.push(opened, &mut on_delta);
    let mut end = 0;
    let mut ends: Vec<usize> = tokens
        .iter()
        .map(|t| {
            stream.push(t, &mut on_delta);
            end += t.len();
            end
        })
        .collect();
    stream.finish(&mut on_delta);
    ends.extend((1..=cut).map(|i| end + i));
    stream.reasoning_tokens(opened.len(), &ends)
}

#[test]
fn reasoning_tokens_are_counted_in_every_format() {
    let tagged = crate::OutputFormat::Tagged;
    let mistral = crate::OutputFormat::Mistral { call_id: false };
    type Case = (&'static str, &'static [&'static str], usize);
    let cases: [Case; 9] = [
        (
            "think",
            &["<think>", "\n", "plan", "</think>", "\n", "yes"],
            2,
        ),
        ("cut off", &["<think>", "a", " b"], 2),
        (
            "after content",
            &["hi ", "<think>", "a", "</think>", "b"],
            1,
        ),
        (
            "channel",
            &["<|channel>thought", "a", "b", "<channel|>", "x"],
            2,
        ),
        ("channel cut off", &["<|channel>thought", "a", "b"], 2),
        (
            "in a held stretch",
            &["<tool_call>", "<think>", "r", "</think>", "x"],
            1,
        ),
        // A token that wrote no text, and one that ends the reasoning and starts the closer.
        ("no text", &["<think>", "a", "", "b</think>", "c"], 3),
        ("no text at the end", &["<think>", "a", ""], 2),
        ("none", &["a long answer ", "with no reasoning"], 0),
    ];
    for (name, tokens, want) in cases {
        assert_eq!(counted(tokens, tagged, false), want, "{name}");
    }
    // A stop sequence inside the reasoning is cut off the reply, so its tokens are never pushed:
    // here each case's last two ends lie past what was.
    let cut: [(&str, &[&str], crate::OutputFormat, bool); 5] = [
        ("think", &["<think>", "a"], tagged, false),
        ("right after the opener", &["<think>"], tagged, false),
        ("opened by the prompt", &[], tagged, true),
        ("channel", &["<|channel>thought"], tagged, false),
        ("mistral", &["\u{FDD3}"], mistral, false),
    ];
    for (name, pushed, format, skip) in cut {
        let opener = usize::from(matches!(pushed.first(), Some(&t) if t != "a"));
        let want = pushed.len() - opener + 2;
        // The opener is found by another route where the request declares no tools.
        for tools in [true, false] {
            assert_eq!(
                counted_past(pushed, 2, format, skip, tools),
                want,
                "stop: {name}, tools: {tools}"
            );
        }
    }
    let after = ["<think>", "a", "</think>", "b"];
    assert_eq!(
        counted_past(&after, 2, tagged, false, true),
        1,
        "stop after reasoning"
    );

    let opened = ["a", " b", "</think>", "yes"];
    assert_eq!(counted(&opened, tagged, true), 2, "opened by the prompt");
    let marked = ["\u{FDD3}", "a", "b", "\u{FDD4}", "x"];
    assert_eq!(counted(&marked, mistral, false), 2, "mistral");
    let marked = ["hi", "\u{FDD3}", "a", "b"];
    assert_eq!(
        counted(&marked, mistral, false),
        2,
        "mistral cut off, after content"
    );
}

/// Pure whitespace between `</think>` (or start of reply) and a parsed tool call must not emit a
/// spurious `Delta::Content` (otherwise templates like Qwen3's treat `content` as non-empty and
/// insert an extra newline on replay, breaking KV prefix reuse). When the block does NOT parse as
/// a call, the whitespace stays intact verbatim.
#[test]
fn leading_whitespace_before_a_tool_call_emits_no_content_unless_unparseable() {
    let call = r#"<tool_call>
{"name": "get_weather", "arguments": {"city": "Paris"}}
</tool_call>"#;
    let long_ws = "   \n\t\n   \n    \n";
    assert!(long_ws.len() > 12, "exercises holding past HOLD");

    for reply in [
        format!("<think>\nPlan.\n</think>\n\n{call}"),
        format!("<think>\nPlan.\n</think>{long_ws}{call}"),
        format!("\n\n{call}"),
        format!("{long_ws}{call}"),
        "\n\n<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>".to_string(),
        "<think>\nPlan.\n</think>\n\n<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>".to_string(),
    ] {
        let (_r, c, t) = run_every_split(&reply, true, true);
        assert_eq!(t.len(), 1, "{reply:?}: {t:?}");
        assert_eq!(c, "", "spurious whitespace content emitted for {reply:?}");
    }

    // Unparseable block keeps its leading whitespace verbatim.
    let bad = "<think>\nPlan.\n</think>\n\n<tool_call>not json</tool_call>";
    let (r, c, t) = run_every_split(bad, true, true);
    assert_eq!(r, "\nPlan.\n");
    assert_eq!(c, "\n\n<tool_call>not json</tool_call>");
    assert!(t.is_empty());
}
