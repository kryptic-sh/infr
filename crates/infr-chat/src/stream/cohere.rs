//! Reading a reply marked with Cohere2MoE's control tokens (North Code):
//! `<|START_THINKING|>`…`<|END_THINKING|>` reasoning, `<|START_TEXT|>`…`<|END_TEXT|>` text, and
//! `<|START_ACTION|>[{"tool_call_id": …, "tool_name": NAME, "parameters": OBJECT}, …]<|END_ACTION|>`
//! calls.
//!
//! Each marker arrives as one character ([`crate::markers`]), so none is ever split between
//! pieces, and the same spelling written as text is just text. What is not a clean reply:
//!
//! - `<|END_THINKING|>` is optional: the reasoning also ends at `<|START_TEXT|>` and
//!   `<|START_ACTION|>`, the block the model writes next;
//! - a reply with a text block and an action block both is accepted leniently, the calls firing
//!   and the text going out as content, though the template writes one or the other;
//! - an action block that is not a JSON array of objects, each with a `tool_name` string and an
//!   object or null `parameters`, goes out as content exactly as it was written between its
//!   markers;
//! - a call to a tool the request did not declare is made when its name could be one
//!   ([`name_like`]);
//! - an action block still open when the reply ends is content, unless the reply was cut before
//!   anything was written into it; one that stays open past [`ACTION_BLOCK_MAX_BYTES`] while the
//!   reply still runs is given up as content from there.

use serde_json::Value;

use super::mistral::name_like;
use super::{CallLimit, Delta, Ranges};
use crate::markers::Marker;
use crate::{ToolCall, ToolSchemas};

/// The most an action block may hold while it is still open; more is not a call.
const ACTION_BLOCK_MAX_BYTES: usize = 4 << 20;

#[derive(Default)]
enum State {
    /// Before any marker and between blocks: the text of the reply, as it is.
    #[default]
    Text,
    /// After `<|START_THINKING|>`: reasoning, until its end or the next block.
    Reasoning,
    /// After `<|START_TEXT|>`: the answer, until `<|END_TEXT|>` or the next block.
    Content,
    /// After `<|START_ACTION|>`: the calls' array, held until `<|END_ACTION|>`.
    Action,
    /// In an action block past the one call the reply may make: what is written there is
    /// dropped.
    Dropped,
}

/// The incremental reader of one Cohere2MoE reply.
#[derive(Default)]
pub(super) struct CohereStream {
    state: State,
    /// The declared tools; a call is read only when the request offers tools.
    tools: Option<ToolSchemas>,
    /// The reply is free text, not held to the call form by a grammar: an action block that
    /// stays open is given up at a size.
    bounded: bool,
    /// The text between `ActionStart` and `ActionEnd` so far, markers left out: the calls'
    /// array, and what goes out as content when it turns out not to be one.
    held: String,
    /// Token log probabilities waiting for the content delta that carries their text.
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

impl CohereStream {
    /// A reader of the reply against the declared `tools`, none of which means no call is read.
    pub(super) fn new(tools: Option<ToolSchemas>) -> Self {
        Self {
            tools,
            bounded: true,
            ..Self::default()
        }
    }

    /// See [`super::ChatStream::in_reasoning`].
    pub(super) fn in_reasoning(&self) -> bool {
        matches!(self.state, State::Reasoning)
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

    /// The reply is over: an action block still open goes out as content, unless the reply was
    /// cut before anything was written into it, which may still have been to come.
    pub(super) fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        self.ends_reasoning = matches!(self.state, State::Reasoning);
        let held = std::mem::take(&mut self.held);
        if matches!(self.state, State::Action) && !(self.cut && held.trim().is_empty()) {
            self.content(held, on_delta);
        }
        self.state = State::Text;
        self.logprobs.clear();
    }

    fn marker(&mut self, marker: Marker, on_delta: &mut dyn FnMut(Delta)) {
        match marker {
            Marker::ThinkingStart => {
                self.abandon(on_delta);
                self.state = State::Reasoning;
            }
            // The reasoning's end says nothing outside it.
            Marker::ThinkingEnd => {
                if matches!(self.state, State::Reasoning) {
                    self.state = State::Text;
                }
            }
            Marker::TextStart => {
                self.abandon(on_delta);
                self.state = State::Content;
            }
            Marker::TextEnd => {
                if matches!(self.state, State::Content) {
                    self.state = State::Text;
                }
            }
            Marker::ActionStart => {
                self.abandon(on_delta);
                if self.tools.is_some() {
                    self.held.clear();
                    self.logprobs.clear();
                    self.state = if self.calls.is_spent() {
                        State::Dropped
                    } else {
                        State::Action
                    };
                }
            }
            Marker::ActionEnd => match self.state {
                State::Action => {
                    self.state = State::Text;
                    self.fire(on_delta);
                }
                State::Dropped => self.state = State::Text,
                State::Text | State::Reasoning | State::Content => {}
            },
            // Another format's markers say nothing here.
            Marker::ToolCalls
            | Marker::Args
            | Marker::CallId
            | Marker::Think
            | Marker::ThinkEnd
            | Marker::Start
            | Marker::End
            | Marker::Channel
            | Marker::Message
            | Marker::Constrain
            | Marker::Return
            | Marker::Call => {}
        }
    }

    /// Give up an action block still being read, if any: its text so far is content.
    fn abandon(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        if matches!(self.state, State::Action) {
            self.state = State::Text;
            let held = std::mem::take(&mut self.held);
            self.content(held, on_delta);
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
    fn text(&mut self, text: &str, on_delta: &mut dyn FnMut(Delta)) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Text | State::Content => self.content(text.to_owned(), on_delta),
            State::Reasoning => {
                self.logprobs.clear();
                self.reasoned.push(self.at, self.at + text.len());
                on_delta(Delta::Reasoning(text.to_owned()));
            }
            State::Action => {
                self.held.push_str(text);
                if self.bounded && self.held.len() > ACTION_BLOCK_MAX_BYTES {
                    self.abandon(on_delta);
                }
            }
            State::Dropped => self.logprobs.clear(),
        }
    }

    /// The action block has closed: its calls go out in order, one per object of the array; a
    /// block that is not one goes out as content, exactly as it was written.
    fn fire(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        let held = std::mem::take(&mut self.held);
        let Some(calls) = self.calls_of(&held) else {
            self.content(held, on_delta);
            return;
        };
        self.logprobs.clear();
        for (name, arguments) in calls {
            if self.calls.admit() {
                on_delta(Delta::ToolCall { name, arguments });
            }
        }
    }

    /// The calls of the action block `held`: each object's `tool_name` and `parameters`, the
    /// arguments a JSON object, an absent or null one `{}`. `None` when the block is not a JSON
    /// array of them: malformed, an item without a string `tool_name` that names a call
    /// ([`Self::name`]), or a `parameters` that is no object. A `tool_call_id` the model wrote is
    /// dropped: streaming's [`Delta::ToolCall`] carries no id, and the server assigns the wire
    /// one.
    fn calls_of(&self, held: &str) -> Option<Vec<(String, String)>> {
        let Value::Array(items) = serde_json::from_str::<Value>(held.trim()).ok()? else {
            return None;
        };
        items
            .into_iter()
            .map(|item| {
                let Value::Object(mut object) = item else {
                    return None;
                };
                let Value::String(written) = object.remove("tool_name")? else {
                    return None;
                };
                let name = self.name(&written)?.to_owned();
                let arguments = match object.remove("parameters") {
                    None | Some(Value::Null) => "{}".to_owned(),
                    Some(value @ Value::Object(_)) => value.to_string(),
                    Some(_) => return None,
                };
                Some((name, arguments))
            })
            .collect()
    }

    /// The name of a call the action block wrote: a declared tool's as written, any other as
    /// [`name_like`] allows it.
    fn name<'a>(&self, written: &'a str) -> Option<&'a str> {
        let declares = |n: &str| self.tools.as_ref().is_some_and(|t| t.declares(n));
        (declares(written) || (!written.is_empty() && name_like(written))).then_some(written)
    }
}

/// The content and calls of a whole Cohere2MoE reply, read against the declared `tools`.
pub fn parse_cohere(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    read_whole(text, tools, CallLimit::default())
}

/// [`parse_cohere`] for a reply that may make one call: the first, what comes after it dropped
/// as [`crate::ChatStream::single_call`] drops it.
pub fn parse_cohere_first(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    read_whole(text, tools, CallLimit::new(true))
}

fn read_whole(text: &str, tools: &ToolSchemas, limit: CallLimit) -> (String, Vec<ToolCall>) {
    let mut stream = CohereStream::new(Some(tools.clone()));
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
#[path = "cohere_tests.rs"]
mod tests;
