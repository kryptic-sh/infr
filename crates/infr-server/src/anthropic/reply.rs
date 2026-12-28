//! The bodies of this API's replies: the message, with its content blocks, stop reason and usage.

use serde::Serialize;
use serde_json::{Map, Value};

use crate::{
    ChatOutcome, Finish,
    oai::tool_call_id,
    turn::{Part, Turn},
};

#[derive(Debug, Serialize)]
pub(super) struct MessageReply {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub model: String,
    pub content: Vec<Block>,
    /// `None` in the message that opens a stream.
    pub stop_reason: Option<&'static str>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Block {
    Thinking {
        thinking: String,
        /// Empty: this server signs nothing and reads no signature back.
        signature: &'static str,
    },
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

#[derive(Debug, Default, Serialize)]
pub(super) struct Usage {
    /// The prompt's tokens that were not read from the cache: the three input counts add up to
    /// the whole prompt.
    pub input_tokens: u32,
    pub cache_creation_input_tokens: u32,
    pub cache_read_input_tokens: u32,
    pub output_tokens: u32,
    /// Left off a reply without reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_tokens_details: Option<OutputDetails>,
}

#[derive(Debug, Serialize)]
pub(super) struct OutputDetails {
    pub thinking_tokens: u32,
}

impl Usage {
    pub(super) fn from_outcome(outcome: &ChatOutcome) -> Self {
        Self {
            input_tokens: outcome.prompt_tokens.saturating_sub(outcome.cached_tokens),
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: outcome.cached_tokens,
            output_tokens: outcome.completion_tokens,
            output_tokens_details: (outcome.reasoning_tokens > 0).then_some(OutputDetails {
                thinking_tokens: outcome.reasoning_tokens,
            }),
        }
    }
}

/// The reply of `turn` to the request with the reply id `id`, answered by `model`; `stop` is the
/// request's stop sequences.
pub(super) fn message(id: String, model: String, turn: Turn, stop: &[String]) -> MessageReply {
    let mut calls = 0;
    let content = turn
        .parts
        .into_iter()
        .map(|part| match part {
            Part::Reasoning(thinking) => Block::Thinking {
                thinking,
                signature: "",
            },
            Part::Text(text) => Block::Text { text },
            Part::ToolCall { name, arguments } => {
                let block = Block::ToolUse {
                    id: tool_call_id(&id, calls),
                    name,
                    input: input_of(arguments),
                };
                calls += 1;
                block
            }
            Part::CustomToolCall { name, input } => {
                let block = Block::ToolUse {
                    id: tool_call_id(&id, calls),
                    name,
                    input: serde_json::json!({ "input": input }),
                };
                calls += 1;
                block
            }
        })
        .collect();
    let (stop_reason, stop_sequence) = stop_reason(turn.finish, stop);
    MessageReply {
        usage: Usage::from_outcome(&turn.outcome),
        id,
        kind: "message",
        role: "assistant",
        model,
        content,
        stop_reason: Some(stop_reason),
        stop_sequence,
    }
}

/// `stop_reason` and `stop_sequence` of a reply that ended with `finish`; `stop` is the request's
/// stop sequences.
pub(super) fn stop_reason(finish: Finish, stop: &[String]) -> (&'static str, Option<String>) {
    match finish {
        Finish::Stop => ("end_turn", None),
        Finish::StopSequence(i) => ("stop_sequence", stop.get(i).cloned()),
        Finish::Length => ("max_tokens", None),
        Finish::ContextFull => ("model_context_window_exceeded", None),
        Finish::ToolCalls => ("tool_use", None),
    }
}

/// A call's arguments as the object a `tool_use` block takes. Arguments that are not one are
/// kept under `value`, as the chat crate keeps them.
pub(super) fn input_of(arguments: String) -> Value {
    match serde_json::from_str(&arguments) {
        Ok(input @ Value::Object(_)) => input,
        other => {
            let value = other.unwrap_or(Value::String(arguments));
            Value::Object(Map::from_iter([("value".to_owned(), value)]))
        }
    }
}
