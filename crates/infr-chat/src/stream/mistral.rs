//! Reading a reply marked with Mistral's control tokens: `[THINK]…[/THINK]` reasoning and
//! `[TOOL_CALLS]name[ARGS]{json}` calls, with `[CALL_ID]id` before `[ARGS]` in some templates.
//!
//! Each marker arrives as one character ([`crate::markers`]), so none is ever split between
//! pieces, and the same spelling written as text is just text.

use serde_json::Value;

use super::{CallLimit, Delta, ObjectScan, Ranges};
use crate::markers::Marker;
use crate::{ToolCall, ToolSchemas};

/// The longest name a call to an undeclared function may have; more is not a call.
const CALL_NAME_MAX_BYTES: usize = 256;
/// The longest `[CALL_ID]` value.
const CALL_ID_MAX_BYTES: usize = 64;
/// The most a call's arguments may hold while their object is still open; more is not a call.
const CALL_ARGS_MAX_BYTES: usize = 4 << 20;
/// What a name the request did not declare never holds, beside whitespace inside it.
const NAME_BARRED: [char; 5] = ['{', '}', '[', ']', '"'];

/// What the text after `[TOOL_CALLS]` has held so far, read a piece at a time so that no piece
/// costs a second read of the ones before it.
#[derive(Default)]
struct NameScan {
    begun: bool,
    spaced: bool,
    /// No undeclared name starts like this, whatever follows.
    ill: bool,
}

impl NameScan {
    fn feed(&mut self, text: &str) {
        for c in text.chars() {
            if c.is_whitespace() {
                self.spaced = self.begun;
            } else {
                self.ill |= self.spaced || NAME_BARRED.contains(&c);
                self.begun = true;
            }
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    Content,
    /// After a call: whitespace is held until what follows it is known.
    AfterCall,
    /// In a call past the last one allowed that a marker out of place broke: what follows is its
    /// text, until a marker that starts something.
    Dropped,
    Reasoning,
    Name,
    Id,
    Args {
        /// The object's scan, once its `{` has arrived.
        scan: Option<ObjectScan>,
    },
}

/// The incremental reader of one marked reply.
#[derive(Default)]
pub(super) struct MarkedStream {
    state: State,
    /// The declared tools; calls are parsed only when the request offers tools. A declared name
    /// is taken whatever it holds.
    tools: Option<ToolSchemas>,
    /// The reply is free text, not held to the call form by a grammar: a call that stays open is
    /// given up at a size.
    bounded: bool,
    /// The text of the call being read, markers left out: what is shown if it turns out not to be
    /// one.
    held: String,
    name_scan: NameScan,
    /// The length of the name in `held`, set when `[ARGS]` or `[CALL_ID]` ends it.
    name_len: usize,
    /// Where the arguments start in `held`, set by `[ARGS]`.
    args_at: usize,
    id_len: usize,
    /// Token log probabilities waiting for the content delta that carries their text.
    logprobs: Vec<crate::TokenLogprob>,
    /// Bytes of the reply read so far, what came before this reader included.
    pub(super) at: usize,
    /// Whether the reply, once over, ended inside its reasoning.
    pub(super) ends_reasoning: bool,
    /// The bytes of the reply that went out as reasoning.
    pub(super) reasoned: Ranges,
    /// The calls the reply may still make, what came before this reader counted in.
    pub(super) calls: CallLimit,
}

impl MarkedStream {
    /// See [`super::ChatStream::in_reasoning`].
    pub(super) fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Reasoning)
    }

    /// A reader of the reply from its byte `at` on.
    pub(super) fn new(tools: Option<ToolSchemas>, at: usize) -> Self {
        Self {
            at,
            tools,
            bounded: true,
            ..Self::default()
        }
    }

    pub(super) fn push(
        &mut self,
        piece: &str,
        logprobs: Vec<crate::TokenLogprob>,
        on_delta: &mut dyn FnMut(Delta),
    ) {
        // A marker's own token has no text in the reply to ride.
        if piece.chars().any(|c| Marker::from_char(c).is_none()) {
            self.logprobs.extend(logprobs);
        }
        let mut from = 0;
        for (at, c) in piece.char_indices() {
            let Some(marker) = Marker::from_char(c) else {
                continue;
            };
            self.segment(&piece[from..at], on_delta);
            self.marker(marker, on_delta);
            self.at += c.len_utf8();
            from = at + c.len_utf8();
        }
        self.segment(&piece[from..], on_delta);
    }

    /// A stretch holding no marker, counted into the reply's bytes.
    fn segment(&mut self, text: &str, on_delta: &mut dyn FnMut(Delta)) {
        self.text(text, on_delta);
        self.at += text.len();
    }

    /// The reply is over: a call that never completed is content, unless the reply has made all
    /// the calls it may.
    pub(super) fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        self.ends_reasoning = matches!(self.state, State::Reasoning);
        self.cut_short(on_delta);
        self.state = State::Content;
        self.held.clear();
        self.logprobs.clear();
    }

    fn marker(&mut self, marker: Marker, on_delta: &mut dyn FnMut(Delta)) {
        match marker {
            Marker::Think => {
                self.cut_short(on_delta);
                self.state = State::Reasoning;
            }
            Marker::ThinkEnd => {
                if matches!(self.state, State::Reasoning) {
                    self.state = State::Content;
                }
            }
            Marker::ToolCalls => {
                self.cut_short(on_delta);
                // Whitespace between two calls is neither's, nor are its tokens' entries.
                self.held.clear();
                self.logprobs.clear();
                self.id_len = 0;
                self.name_scan = NameScan::default();
                self.state = if self.tools.is_some() {
                    State::Name
                } else {
                    State::Content
                };
            }
            Marker::CallId if matches!(self.state, State::Name) => {
                self.name_len = self.held.len();
                self.state = State::Id;
            }
            Marker::Args if matches!(self.state, State::Name | State::Id) => {
                if matches!(self.state, State::Name) {
                    self.name_len = self.held.len();
                }
                self.args_at = self.held.len();
                self.state = State::Args { scan: None };
            }
            // Another format's markers say nothing here.
            Marker::Start
            | Marker::End
            | Marker::Channel
            | Marker::Message
            | Marker::Constrain
            | Marker::Return
            | Marker::Call
            | Marker::ThinkingStart
            | Marker::ThinkingEnd
            | Marker::TextStart
            | Marker::TextEnd
            | Marker::ActionStart
            | Marker::ActionEnd => {}
            // A marker out of place is dropped, as every control token is.
            Marker::CallId | Marker::Args => {
                if matches!(self.state, State::Args { .. }) {
                    let dropped = self.calls.is_spent();
                    self.cut_short(on_delta);
                    if dropped {
                        self.state = State::Dropped;
                    }
                }
            }
        }
    }

    /// Give up a call that something interrupted before it was complete: dropped when it is one
    /// too many, else [`abandoned`](Self::abandon).
    fn cut_short(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        let reading = matches!(self.state, State::Name | State::Id | State::Args { .. });
        if reading && self.calls.is_spent() {
            self.held.clear();
            self.logprobs.clear();
            self.state = State::Content;
        } else {
            self.abandon(on_delta);
        }
    }

    /// Give up the call being read, if any: its text is content.
    fn abandon(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        if matches!(self.state, State::Name | State::Id | State::Args { .. }) {
            let held = std::mem::take(&mut self.held);
            self.content(held, on_delta);
            self.state = State::Content;
        }
    }

    fn content(&mut self, text: String, on_delta: &mut dyn FnMut(Delta)) {
        if text.is_empty() {
            return;
        }
        for lp in self.logprobs.drain(..) {
            on_delta(Delta::Logprob(lp));
        }
        on_delta(Delta::Content(text));
    }

    /// A stretch of text holding no marker.
    fn text(&mut self, mut text: &str, on_delta: &mut dyn FnMut(Delta)) {
        while !text.is_empty() {
            match &mut self.state {
                State::Content => {
                    self.content(text.to_owned(), on_delta);
                    return;
                }
                State::AfterCall => {
                    self.held.push_str(text);
                    if !text.trim().is_empty() {
                        let held = std::mem::take(&mut self.held);
                        self.state = State::Content;
                        self.content(held, on_delta);
                    }
                    return;
                }
                State::Dropped => {
                    self.logprobs.clear();
                    return;
                }
                State::Reasoning => {
                    self.logprobs.clear();
                    self.reasoned.push(self.at, self.at + text.len());
                    on_delta(Delta::Reasoning(text.to_owned()));
                    return;
                }
                State::Name => {
                    self.held.push_str(text);
                    self.name_scan.feed(text);
                    // The whitespace around a name counts: there may be no end of it.
                    let undeclarable = self.name_scan.ill || self.held.len() > CALL_NAME_MAX_BYTES;
                    let declared = || {
                        let tools = self.tools.as_ref();
                        tools.is_some_and(|t| t.declares_prefix(&self.held))
                    };
                    if undeclarable && !declared() {
                        self.abandon(on_delta);
                    }
                    return;
                }
                State::Id => {
                    // Kept for the content of a call that fails; no part of the name.
                    self.held.push_str(text);
                    self.id_len += text.len();
                    if self.bounded && self.id_len > CALL_ID_MAX_BYTES {
                        self.abandon(on_delta);
                    }
                    return;
                }
                State::Args { scan } => {
                    let mut end = None;
                    let mut not_object = false;
                    for (i, b) in text.bytes().enumerate() {
                        match scan {
                            Some(scan) => {
                                if scan.feed(b) {
                                    end = Some(i + 1);
                                    break;
                                }
                            }
                            None if b == b'{' => *scan = Some(ObjectScan::opened_json()),
                            None if b.is_ascii_whitespace() => {}
                            None => {
                                not_object = true;
                                break;
                            }
                        }
                    }
                    let taken = end.unwrap_or(text.len());
                    self.held.push_str(&text[..taken]);
                    text = &text[taken..];
                    if not_object || (self.bounded && self.held.len() > CALL_ARGS_MAX_BYTES) {
                        self.abandon(on_delta);
                    } else if end.is_some() {
                        self.fire(on_delta);
                    }
                }
            }
        }
    }

    /// The arguments' object has closed: emit the call, or give it up when it does not parse or
    /// its name is none.
    fn fire(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        let call = self.name().and_then(|name| {
            let args: Value = serde_json::from_str(&self.held[self.args_at..]).ok()?;
            Some((name.to_owned(), args.to_string()))
        });
        let Some((name, arguments)) = call else {
            self.abandon(on_delta);
            return;
        };
        self.held.clear();
        self.logprobs.clear();
        self.state = State::AfterCall;
        if self.calls.admit() {
            on_delta(Delta::ToolCall { name, arguments });
        }
    }

    /// The call's name: a declared one as written, else what was written without the whitespace
    /// around it.
    fn name(&self) -> Option<&str> {
        let written = &self.held[..self.name_len];
        let declares = |n: &str| self.tools.as_ref().is_some_and(|t| t.declares(n));
        if declares(written) {
            return Some(written);
        }
        let name = written.trim();
        (declares(name) || (!name.is_empty() && name_like(name))).then_some(name)
    }
}

/// Whether `name` could be the name of a function the request did not declare.
pub(super) fn name_like(name: &str) -> bool {
    name.len() <= CALL_NAME_MAX_BYTES
        && name
            .chars()
            .all(|c| !c.is_whitespace() && !NAME_BARRED.contains(&c))
}

/// The content and calls of a whole marked reply that a grammar held to the declared `tools`.
pub fn parse_marked(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    read_whole(text, tools, CallLimit::default())
}

/// [`parse_marked`] for a reply that may make one call: the first, what comes after it read as
/// [`crate::ChatStream::single_call`] reads it.
pub fn parse_marked_first(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    read_whole(text, tools, CallLimit::new(true))
}

fn read_whole(text: &str, tools: &ToolSchemas, limit: CallLimit) -> (String, Vec<ToolCall>) {
    let mut stream = MarkedStream::new(Some(tools.clone()), 0);
    stream.bounded = false;
    stream.calls = limit;
    let (mut content, mut calls) = (String::new(), Vec::new());
    let mut on_delta = |delta| match delta {
        Delta::Content(t) => content.push_str(&t),
        Delta::ToolCall { name, arguments } => calls.push(ToolCall {
            name,
            arguments: serde_json::from_str(&arguments).expect("serialized just above"),
            id: None,
            arguments_not_json: false,
        }),
        Delta::Reasoning(_) | Delta::CustomToolCall { .. } | Delta::Logprob(_) => {}
    };
    stream.push(text, Vec::new(), &mut on_delta);
    stream.finish(&mut on_delta);
    (content, calls)
}

#[cfg(test)]
#[path = "mistral_tests.rs"]
mod tests;
