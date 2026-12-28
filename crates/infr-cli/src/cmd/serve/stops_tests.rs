//! Where stop sequences are matched in a reply that reasons, through the serve backends' own
//! reply path.

use std::sync::{Arc, atomic::AtomicBool};

use infr_chat::{ChatStream, Delta, OutputFormat, REASONING_WS_MAX_BYTES};
use infr_server::{Finish, GenParams};

use super::reply::run_chat;
use super::stops::ReplyStops;
use super::tests::{ScriptBackend, user_hi, weather_tools};

/// A template whose prompt ends inside a reasoning block.
const OPENS: &str = "{{ messages[0].content }}<think>\n";
/// One that leaves the model to open it.
const PLAIN: &str = "{{ messages[0].content }}";

/// A reply's reasoning, text, calls and finish.
type Read = (String, String, usize, Finish);

fn read(template: &str, pieces: &[&'static str], params: &GenParams, tools: bool) -> Read {
    let be = ScriptBackend::with_template(template, true, pieces);
    let tools = tools.then(weather_tools);
    let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), 0);
    let outcome = run_chat(
        &be,
        &user_hi(),
        tools.as_ref(),
        None,
        params,
        &Arc::new(AtomicBool::new(false)),
        &mut |delta| match delta {
            Delta::Reasoning(t) => reasoning.push_str(&t),
            Delta::Content(t) => text.push_str(&t),
            Delta::ToolCall { .. } | Delta::CustomToolCall { .. } => calls += 1,
            Delta::Logprob(_) => {}
        },
    )
    .expect("a reply");
    (reasoning, text, calls, outcome.finish)
}

fn stopping_at(stop: &[&str], outside: bool) -> GenParams {
    GenParams {
        stop: stop.iter().map(|s| (*s).to_owned()).collect(),
        stop_outside_reasoning: outside,
        ..Default::default()
    }
}

fn want(reasoning: &str, text: &str, calls: usize, finish: Finish) -> Read {
    (reasoning.into(), text.into(), calls, finish)
}

/// The blank line a model writes between its reasoning and its answer does not count either.
#[test]
fn a_stop_sequence_is_not_matched_in_reasoning_the_prompt_opened() {
    let pieces = [
        "a\n\n", "b\n", "</thi", "nk>", "\n\n", "Hello", "\n\n", "World",
    ];
    assert_eq!(
        read(OPENS, &pieces, &stopping_at(&["\n\n"], true), false),
        want("a\n\nb\n", "\n\nHello", 0, Finish::StopSequence(0))
    );
    // The other routes match the whole reply, as before.
    assert_eq!(
        read(OPENS, &pieces, &stopping_at(&["\n\n"], false), false),
        want("a", "", 0, Finish::StopSequence(0))
    );
}

#[test]
fn a_stop_sequence_is_not_matched_in_reasoning_the_model_opened() {
    let pieces = ["<th", "ink>x STOP", "</think>", "y ST", "OP z"];
    assert_eq!(
        read(PLAIN, &pieces, &stopping_at(&["STOP"], true), false),
        want("x STOP", "y ", 0, Finish::StopSequence(0))
    );
    // The same text in one piece, as a diffusion model hands it over.
    let one = ["<think>x STOP</think>y STOP z"];
    assert_eq!(
        read(PLAIN, &one, &stopping_at(&["STOP"], true), false),
        want("x STOP", "y ", 0, Finish::StopSequence(0))
    );
}

#[test]
fn a_stop_sequence_does_not_straddle_the_end_of_the_reasoning() {
    let pieces = ["a</th", "ink>Dz"];
    assert_eq!(
        read(OPENS, &pieces, &stopping_at(&["</think>D"], true), false),
        want("a", "Dz", 0, Finish::Stop)
    );
}

/// What the matcher holds back as a possible stop goes out ahead of the reasoning after it: here
/// it holds `y `, which begins the stop sequence, when the reasoning block opens.
#[test]
fn text_held_for_a_stop_sequence_stays_ahead_of_the_reasoning_after_it() {
    let pieces = ["Say ", "<think>r</think>", "done"];
    let splitter = ChatStream::new(None, true, TAGGED);
    let mut stops = ReplyStops::new(vec!["y !".to_owned()], Some(splitter));
    let mut out = String::new();
    for piece in pieces {
        out.extend(stops.push(piece, Vec::new()).into_iter().map(|r| r.text));
    }
    out.extend(stops.flush().into_iter().map(|r| r.text));
    assert_eq!(out, pieces.concat());
}

const TAGGED: OutputFormat = OutputFormat::Tagged;
const MISTRAL: OutputFormat = OutputFormat::Mistral { call_id: false };

/// The reply's reasoning, its text and the stop sequence that ended it.
type Cut = (String, String, Option<String>);

/// A reply handed over in `pieces`, through the matcher and then the reply's reader, as the
/// backends' reply path does it. `outside` matches only outside the reasoning.
fn cut(pieces: &[&str], stop: &str, outside: bool, thinking: bool, format: OutputFormat) -> Cut {
    let splitter = || ChatStream::new(None, thinking, format);
    let mut stops = ReplyStops::new(vec![stop.to_owned()], outside.then(splitter));
    let mut reader = splitter();
    let (mut reasoning, mut text) = (String::new(), String::new());
    let mut take = |delta| match delta {
        Delta::Reasoning(t) => reasoning.push_str(&t),
        Delta::Content(t) => text.push_str(&t),
        Delta::ToolCall { .. } | Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    for piece in pieces {
        for run in stops.push(piece, Vec::new()) {
            reader.push(&run.text, &mut take);
        }
        if stops.hit() {
            break;
        }
    }
    for run in stops.flush() {
        reader.push(&run.text, &mut take);
    }
    reader.finish(&mut take);
    (reasoning, text, stops.matched().map(str::to_owned))
}

/// `reply` whole, a character at a time, and split in two and in three at every place.
fn splits(reply: &str) -> Vec<Vec<&str>> {
    let ends: Vec<usize> = reply
        .char_indices()
        .map(|(i, c)| i + c.len_utf8())
        .collect();
    let mut all = vec![vec![reply]];
    let mut start = 0;
    let each = ends.iter().map(|&end| {
        let piece = &reply[start..end];
        start = end;
        piece
    });
    all.push(each.collect());
    let inner = &ends[..ends.len() - 1];
    for (i, &a) in inner.iter().enumerate() {
        all.push(vec![&reply[..a], &reply[a..]]);
        for &b in &inner[i + 1..] {
            all.push(vec![&reply[..a], &reply[a..b], &reply[b..]]);
        }
    }
    all
}

const STOPS: [&str; 5] = ["<", "think", "channel", "thought", "\n\n"];

/// Replies whose reasoning the model opens itself, the stop sequences standing only in the
/// markers, the reasoning and the whitespace before the opener.
const REASONED: [(&str, OutputFormat); 5] = [
    ("<think>r think</think>done", TAGGED),
    ("\n\n<think>r < thought</think>done", TAGGED),
    ("<|channel>thought channel<channel|>done", TAGGED),
    ("<|channel|>thought r<channel|>done", TAGGED),
    ("\n\n\u{FDD3}r think\u{FDD4}done", MISTRAL),
];

#[test]
fn an_opener_the_model_writes_is_no_part_of_the_answer() {
    // Each stop sequence and reply that some split of reads otherwise.
    let mut wrong = std::collections::BTreeSet::new();
    for (reply, format) in REASONED {
        // With thinking off only a `<think>` or a channel head that opens the reply counts, so
        // the answer is read the same way.
        for thinking in [true, false] {
            // What the reply reads as with nothing to stop it.
            let whole = cut(&[reply], "never", false, thinking, format);
            for stop in STOPS {
                for pieces in splits(reply) {
                    if cut(&pieces, stop, true, thinking, format) != whole {
                        wrong.insert((stop, reply));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Text that only begins like an opener is the answer's, matched as on the other routes however
/// it arrives, at the reply's end too.
#[test]
fn text_that_only_begins_like_an_opener_is_matched() {
    for reply in [
        "<table>thin",
        "<thin",
        "a<thi",
        "<",
        "\n\n",
        "\n\n<thin",
        "\n\nHi <<thin",
        "<|channel>other",
        "<|chan",
        "  <|channel>thought",
    ] {
        for thinking in [true, false] {
            for stop in STOPS {
                let want = cut(&[reply], stop, false, thinking, TAGGED);
                for pieces in splits(reply) {
                    assert_eq!(
                        cut(&pieces, stop, true, thinking, TAGGED),
                        want,
                        "{stop:?} {pieces:?} thinking: {thinking}"
                    );
                }
            }
        }
    }
}

/// However a reply with both is split, it reads as it does whole.
#[test]
fn a_split_reply_reads_as_the_whole_one() {
    for reply in [
        "a<thi<think>r</think>b<c",
        "<<think>think</think>\n\nthought\n\nx",
        "<think>r</think><think>",
        "<|channel>thought r<channel|>\n\nthe thought",
    ] {
        for stop in STOPS {
            let want = cut(&[reply], stop, true, true, TAGGED);
            for pieces in splits(reply) {
                let got = cut(&pieces, stop, true, true, TAGGED);
                assert_eq!(got, want, "{stop:?} {pieces:?}");
            }
        }
    }
}

/// Whitespace before an opener is held only so far: a model stuck on line breaks is stopped
/// right after.
#[test]
fn a_reply_of_whitespace_only_is_stopped_soon_after_the_held_cap() {
    for thinking in [true, false] {
        let splitter = ChatStream::new(None, thinking, TAGGED);
        let mut stops = ReplyStops::new(vec!["\n\n".to_owned()], Some(splitter));
        let mut taken = 0;
        while !stops.hit() && taken < 10 * REASONING_WS_MAX_BYTES {
            stops.push("\n", Vec::new());
            taken += 1;
        }
        assert_eq!(taken, REASONING_WS_MAX_BYTES + 1, "thinking: {thinking}");
    }
}

/// Whitespace after the reasoning is passed by only so far too. What was passed by stays so: the
/// stop sequence is matched in what follows it.
#[test]
fn line_breaks_after_the_reasoning_are_stopped_soon_after_the_cap() {
    for thinking in [true, false] {
        let splitter = ChatStream::new(None, thinking, TAGGED);
        let mut stops = ReplyStops::new(vec!["\n\n".to_owned()], Some(splitter));
        stops.push("<think>r</think>", Vec::new());
        let mut taken = 0;
        while !stops.hit() && taken < 10 * REASONING_WS_MAX_BYTES {
            stops.push("\n", Vec::new());
            taken += 1;
        }
        assert_eq!(taken, REASONING_WS_MAX_BYTES + 2, "thinking: {thinking}");
    }
}

#[test]
fn only_more_whitespace_after_the_reasoning_than_the_cap_is_read_by_the_stops() {
    let cap = REASONING_WS_MAX_BYTES;
    for len in [cap - 1, cap, cap + 1] {
        let reply = format!("<think>r</think>{}done", "\n".repeat(len));
        let chars: Vec<&str> = reply.split_inclusive(|_: char| true).collect();
        for thinking in [true, false] {
            let whole = cut(&[&reply], "never", false, thinking, TAGGED);
            let want = if len > cap {
                ("r".to_owned(), "\n".repeat(cap), Some("\n".to_owned()))
            } else {
                whole
            };
            for pieces in [&[reply.as_str()][..], &chars] {
                let got = cut(pieces, "\n", true, thinking, TAGGED);
                assert_eq!(got, want, "{len} thinking: {thinking}");
            }
        }
    }
}

/// Past the cap the whitespace is the answer's, which a stop sequence matches. The opener after it
/// is still held, and the splitter reads the reply as it would have.
#[test]
fn an_opener_after_more_whitespace_than_is_held_leaves_the_whitespace_to_the_stops() {
    let cap = REASONING_WS_MAX_BYTES;
    for len in [cap - 1, cap, cap + 1] {
        let reply = format!("{}<think>r</think>done", "\n".repeat(len));
        let chars: Vec<&str> = reply.split_inclusive(|_: char| true).collect();
        for thinking in [true, false] {
            let whole = cut(&[&reply], "never", false, thinking, TAGGED);
            for pieces in [&[reply.as_str()][..], &chars] {
                let blank = cut(pieces, "\n\n", true, thinking, TAGGED);
                if len > cap {
                    let stopped = (String::new(), String::new(), Some("\n\n".to_owned()));
                    assert_eq!(blank, stopped, "{len} thinking: {thinking}");
                } else {
                    assert_eq!(blank, whole, "{len} thinking: {thinking}");
                }
                assert_eq!(cut(pieces, "<", true, thinking, TAGGED), whole, "{len}");
            }
        }
    }
}

/// Text that was held goes out with its tokens' log probabilities, each with or after the text it
/// stands for, in order.
#[test]
fn held_text_keeps_its_log_probabilities() {
    for pieces in [
        &["\n", "<t", "able>"][..],
        &["<th", "ink>r</th", "ink>a"],
        &["\n\n", "<thin"],
    ] {
        let splitter = ChatStream::new(None, true, TAGGED);
        let mut stops = ReplyStops::new(vec!["never".to_owned()], Some(splitter));
        let mut runs = Vec::new();
        for (id, piece) in (0..).zip(pieces) {
            let lp = infr_chat::TokenLogprob::unresolved(id, -1.0, Vec::new());
            runs.extend(stops.push(piece, vec![lp]));
        }
        runs.extend(stops.flush());
        let ends: Vec<usize> = pieces
            .iter()
            .scan(0, |at, piece| {
                *at += piece.len();
                Some(*at)
            })
            .collect();
        let (mut text, mut ids) = (String::new(), Vec::new());
        for run in runs {
            text.push_str(&run.text);
            for lp in run.logprobs {
                assert!(text.len() >= ends[lp.token as usize], "{pieces:?}: early");
                ids.push(lp.token);
            }
        }
        assert_eq!(text, pieces.concat());
        assert_eq!(
            ids,
            (0..pieces.len() as u32).collect::<Vec<_>>(),
            "{pieces:?}"
        );
    }
}

#[test]
fn a_tool_call_is_read_after_reasoning_that_holds_a_stop_sequence() {
    let call = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Pula"}}</tool_call>"#;
    let pieces = ["STOP</think>", call];
    assert_eq!(
        read(OPENS, &pieces, &stopping_at(&["STOP"], true), true),
        // The server is who says `tool_calls`, having seen the call.
        want("STOP", "", 1, Finish::Stop)
    );
    // Outside the reasoning, a call's own text is matched as before.
    assert_eq!(
        read(OPENS, &pieces, &stopping_at(&["Pula"], true), true).3,
        Finish::StopSequence(0)
    );
}

/// A reply held to a schema does not reason: all of it is matched.
#[test]
fn a_constrained_reply_is_matched_from_its_start() {
    let params = GenParams {
        response_format: Some(infr_server::ResponseFormat::JsonObject),
        ..stopping_at(&["END"], true)
    };
    let pieces = [r#"{"a":"END"}"#];
    assert_eq!(
        read(OPENS, &pieces, &params, false),
        want("", r#"{"a":""#, 0, Finish::StopSequence(0))
    );
}
