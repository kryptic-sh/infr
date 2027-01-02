//! Reading a reply in OpenAI's harmony format: messages of a header and a body,
//! `<|start|>ROLE<|channel|>CHANNEL<|message|>BODY<|end|>`.
//!
//! The `analysis` channel is reasoning, `final` and a `commentary` without a recipient are
//! content, and a message `to=functions.NAME`, named in its role or its channel, is a tool call
//! whose body is the arguments' object. The reply ends at `<|return|>` or `<|call|>`; `<|end|>`
//! only closes a message.
//!
//! What is not a clean reply:
//!
//! - a call that cannot be made (no tools offered, another recipient, arguments that are not a
//!   whole JSON object) goes out as reasoning;
//! - a message of a role other than `assistant` is reasoning;
//! - a message of another channel, or of none, is content;
//! - a reply that holds no marker is content, and so is text ahead of the first marker that is
//!   no part of a header;
//! - a header with no `<|message|>` is dropped, unless it runs past [`HEADER_MAX_BYTES`] and the
//!   longest name of [`super::ChatStream::header_names`] together, from where it is content;
//! - a call with an empty body has the arguments `{}`, unless the reply was cut short inside it.
//!
//! Each marker arrives as one character ([`crate::markers`]), so none is ever split between
//! pieces, and no marker is ever part of what goes out.

use std::ops::Range;

use serde_json::Value;

use super::{CallLimit, Delta, Ranges};
use crate::markers::{Marker, strip_markers};
use crate::{ToolCall, ToolSchemas};

/// The longest header beside the longest declared tool name, which a call's header holds: more
/// is text that never became a message.
const HEADER_MAX_BYTES: usize = 256;

/// The recipient prefix of a function call.
const FUNCTIONS: &str = "functions.";

enum State {
    /// Between messages or in a header; the text of it so far, channel and constrain markers
    /// included.
    Header(String),
    Body(Body),
    /// `<|return|>` or `<|call|>` came.
    Over,
}

enum Body {
    Reasoning,
    Content,
    Call {
        name: String,
        arguments: String,
        /// Where the arguments lie in the reply.
        span: Option<Range<usize>>,
    },
}

/// The incremental reader of one harmony reply.
pub(super) struct HarmonyStream {
    state: State,
    /// The declared tools; a call is made only when the request offers tools.
    tools: Option<ToolSchemas>,
    /// The bytes past which a header is one no longer.
    header_max_bytes: usize,
    /// A marker has arrived: text is then protocol until a message's body.
    marked: bool,
    /// Token log probabilities of the piece being read, for its first content.
    logprobs: Vec<crate::TokenLogprob>,
    /// Bytes of the reply read so far.
    pub(super) at: usize,
    /// Whether the reply, once over, ended inside its reasoning.
    pub(super) ends_reasoning: bool,
    /// The bytes of the reply that went out as reasoning.
    pub(super) reasoned: Ranges,
    /// The reply stopped before the model ended it.
    pub(super) cut: bool,
    /// The calls the reply may still make.
    pub(super) calls: CallLimit,
}

impl HarmonyStream {
    pub(super) fn new(tools: Option<ToolSchemas>) -> Self {
        Self {
            state: State::Header(String::new()),
            header_max_bytes: HEADER_MAX_BYTES,
            tools,
            marked: false,
            logprobs: Vec::new(),
            at: 0,
            ends_reasoning: false,
            reasoned: Ranges::default(),
            cut: false,
            calls: CallLimit::default(),
        }
    }

    /// See [`super::ChatStream::header_names`].
    pub(super) fn header_names(&mut self, declared: &ToolSchemas) {
        self.header_max_bytes = HEADER_MAX_BYTES + declared.name_max_bytes();
    }

    /// See [`super::ChatStream::in_reasoning`].
    pub(super) fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Body(Body::Reasoning))
    }

    /// Whether the text pushed so far ends inside a message's body.
    pub(super) fn in_message(&self) -> bool {
        matches!(self.state, State::Body(_))
    }

    pub(super) fn push(
        &mut self,
        piece: &str,
        logprobs: Vec<crate::TokenLogprob>,
        on_delta: &mut dyn FnMut(Delta),
    ) {
        self.logprobs = logprobs;
        let mut from = 0;
        for (at, c) in piece.char_indices() {
            let Some(marker) = Marker::from_char(c) else {
                continue;
            };
            self.text(&piece[from..at], on_delta);
            self.marker(marker, on_delta);
            self.at += c.len_utf8();
            from = at + c.len_utf8();
        }
        self.text(&piece[from..], on_delta);
        // What did not go out as content has no logprobs to show.
        self.logprobs.clear();
    }

    /// The reply is over: a message still open ends here.
    pub(super) fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        self.ends_reasoning = self.in_reasoning();
        match std::mem::replace(&mut self.state, State::Over) {
            State::Header(header) if !self.marked => content(header, &mut self.logprobs, on_delta),
            // Arguments not begun may be still to come.
            State::Body(Body::Call { arguments, .. })
                if self.cut && arguments.trim().is_empty() => {}
            State::Body(body) => self.ends_reasoning |= self.close(body, on_delta),
            State::Header(_) | State::Over => {}
        }
    }

    fn marker(&mut self, marker: Marker, on_delta: &mut dyn FnMut(Delta)) {
        if matches!(self.state, State::Over) {
            return;
        }
        if !std::mem::replace(&mut self.marked, true) {
            self.opening(on_delta);
        }
        match marker {
            Marker::Start | Marker::End | Marker::Return | Marker::Call => {
                let next = if matches!(marker, Marker::Return | Marker::Call) {
                    State::Over
                } else {
                    State::Header(String::new())
                };
                if let State::Body(body) = std::mem::replace(&mut self.state, next) {
                    self.close(body, on_delta);
                }
            }
            Marker::Channel => {
                if let State::Header(header) = &mut self.state {
                    header.push(marker.as_char());
                    return;
                }
                let next = State::Header(marker.as_str().to_owned());
                if let State::Body(body) = std::mem::replace(&mut self.state, next) {
                    self.close(body, on_delta);
                }
            }
            Marker::Constrain => {
                if let State::Header(header) = &mut self.state {
                    header.push(marker.as_char());
                }
            }
            Marker::Message => {
                if let State::Header(header) = &self.state {
                    let body = self.body_of(header);
                    self.state = State::Body(body);
                }
            }
            // Another format's markers say nothing here.
            Marker::ToolCalls
            | Marker::Args
            | Marker::CallId
            | Marker::Think
            | Marker::ThinkEnd
            | Marker::ThinkingStart
            | Marker::ThinkingEnd
            | Marker::TextStart
            | Marker::TextEnd
            | Marker::ActionStart
            | Marker::ActionEnd => {}
        }
    }

    /// The first marker has arrived: what came before it is the rest of the header the prompt
    /// opened, a role and a recipient, or else text of the answer.
    fn opening(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        let State::Header(header) = &mut self.state else {
            return;
        };
        let part_of_header = header
            .split_whitespace()
            .all(|w| w == "assistant" || w.starts_with("to="));
        if !part_of_header {
            content(std::mem::take(header), &mut self.logprobs, on_delta);
        }
    }

    /// A stretch of text holding no marker.
    fn text(&mut self, text: &str, on_delta: &mut dyn FnMut(Delta)) {
        if text.is_empty() {
            return;
        }
        let at = self.at;
        self.at += text.len();
        match &mut self.state {
            State::Header(header) => {
                header.push_str(text);
                if header.len() > self.header_max_bytes {
                    let text = strip_markers(header).into_owned();
                    self.state = State::Body(Body::Content);
                    content(text, &mut self.logprobs, on_delta);
                }
            }
            State::Body(Body::Reasoning) => {
                self.reasoned.push(at, at + text.len());
                on_delta(Delta::Reasoning(text.to_owned()));
            }
            State::Body(Body::Content) => content(text.to_owned(), &mut self.logprobs, on_delta),
            State::Body(Body::Call {
                arguments, span, ..
            }) => {
                arguments.push_str(text);
                let from = span.as_ref().map_or(at, |s| s.start);
                *span = Some(from..at + text.len());
            }
            State::Over => {}
        }
    }

    /// What the message with `header` is.
    fn body_of(&self, header: &str) -> Body {
        let mut segments = header.split(Marker::Channel.as_char());
        let role = segments.next().unwrap_or_default();
        let channels: Vec<&str> = segments.collect();
        let words = |text: &'_ str| {
            text.split(|c: char| c.is_whitespace() || c == Marker::Constrain.as_char())
                .filter(|w| !w.is_empty())
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let role = words(role);
        if role
            .first()
            .is_some_and(|w| w != "assistant" && !w.starts_with("to="))
        {
            return Body::Reasoning;
        }
        let recipient = role
            .into_iter()
            .chain(channels.iter().flat_map(|c| words(c)))
            .filter_map(|w| w.strip_prefix("to=").map(str::to_owned))
            .find(|w| w != "assistant");
        if let Some(recipient) = recipient {
            let declared = |n: &str| self.tools.as_ref().is_some_and(|t| t.declares(n));
            let name = match recipient.strip_prefix(FUNCTIONS) {
                Some(name) => Some(name.to_owned()).filter(|n| !n.is_empty()),
                None => Some(recipient.clone()).filter(|n| declared(n)),
            };
            return match name {
                Some(name) if self.tools.is_some() => Body::Call {
                    name,
                    arguments: String::new(),
                    span: None,
                },
                _ => Body::Reasoning,
            };
        }
        let channel = channels
            .last()
            .and_then(|c| words(c).into_iter().find(|w| !w.starts_with("to=")));
        if channel.as_deref() == Some("analysis") {
            Body::Reasoning
        } else {
            Body::Content
        }
    }

    /// The message `body` is over: a call is made, when it is whole. Returns whether it was
    /// refused and went out as reasoning.
    fn close(&mut self, body: Body, on_delta: &mut dyn FnMut(Delta)) -> bool {
        let Body::Call {
            name,
            arguments,
            span,
        } = body
        else {
            return false;
        };
        let written = if arguments.trim().is_empty() {
            "{}"
        } else {
            &arguments
        };
        match serde_json::from_str::<Value>(written) {
            Ok(value @ Value::Object(_)) => {
                if self.calls.admit() {
                    on_delta(Delta::ToolCall {
                        name,
                        arguments: value.to_string(),
                    });
                }
            }
            _ => {
                if let Some(span) = span {
                    self.reasoned.push(span.start, span.end);
                }
                on_delta(Delta::Reasoning(arguments));
                return true;
            }
        }
        false
    }
}

fn content(text: String, logprobs: &mut Vec<crate::TokenLogprob>, on_delta: &mut dyn FnMut(Delta)) {
    if text.is_empty() {
        return;
    }
    for lp in logprobs.drain(..) {
        on_delta(Delta::Logprob(lp));
    }
    on_delta(Delta::Content(text));
}

/// The content and calls of a whole harmony reply, for one a grammar held to the declared
/// `tools`; with `single`, the first call alone.
pub fn parse_harmony(text: &str, tools: &ToolSchemas, single: bool) -> (String, Vec<ToolCall>) {
    let mut stream = HarmonyStream::new(Some(tools.clone()));
    stream.header_names(tools);
    stream.calls = CallLimit::new(single);
    // A grammar writes a call's arguments whole: none written is a reply cut short.
    stream.cut = true;
    let (mut all_content, mut calls) = (String::new(), Vec::new());
    let mut on_delta = |delta| match delta {
        Delta::Content(t) => all_content.push_str(&t),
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
    (all_content, calls)
}

#[cfg(test)]
#[path = "harmony_tests.rs"]
mod tests;
