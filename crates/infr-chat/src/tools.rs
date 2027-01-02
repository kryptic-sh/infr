//! Parsing model OUTPUT back into tool calls, whatever dialect wrote them. Pure logic, no IO.

mod blocks;
mod hermes;
mod object;
mod pipe;
mod trace;
mod xml;

use std::ops::ControlFlow;

use serde_json::Value;

use crate::tool_schemas::ToolSchemas;

pub use blocks::{Body, CallBlocks, Found};
pub use hermes::parse_hermes_tool_calls;
pub use hermes::{HERMES_CLOSE, HERMES_OPEN};
pub use object::{ObjectScan, is_separator, reading_start};
pub use pipe::parse_tool_calls;
pub use pipe::{PipeEnd, TC_CLOSE, TC_OPEN, pipe_block_end};
pub use trace::{Origins, Traced};

use hermes::parse_hermes_body;
use pipe::parse_pipe_body;
use trace::{Trace, remove_spans_traced};

/// OpenAI `tool_choice`: a policy (`"auto"`, `"none"`, `"required"`), a specific function
/// chosen by name (`{"type":"function","function":{"name":..}}`), or a specific custom tool
/// chosen by name (`{"type":"custom","name":..}`). Kept as an enum rather than a raw string so
/// a tool literally named `"auto"`, `"none"`, or `"required"` stays distinct from the policies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// Let the model decide whether to call a tool (`"auto"`).
    Auto,
    /// Do not call any tool (`"none"`).
    None,
    /// Force the model to call at least one declared tool (`"required"`).
    Required,
    /// Force the model to call the named function (`{"type":"function","function":{"name":..}}`).
    Function(String),
    /// Force the model to call the named custom tool (`{"type":"custom","name":..}`).
    Custom(String),
}

/// Grammar syntax accepted by an OpenAI Responses API `custom` tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarSyntax {
    Lark,
    Regex,
}

/// Input format declared on an OpenAI Responses API `custom` tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CustomToolFormat {
    Text,
    Grammar {
        syntax: GrammarSyntax,
        definition: String,
    },
}

/// Metadata for an OpenAI Responses API `type: "custom"` tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomTool {
    pub name: String,
    pub format: CustomToolFormat,
}

/// One parsed tool invocation from the model's `<|tool_call>…<tool_call|>` block.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    /// The OpenAI `tool_calls[].id` this call was replayed with, handed to the chat template so
    /// templates that pair a call with its `tool` result by id (and Mistral's, which refuses a
    /// call without one) render it. `None` for calls parsed out of fresh model output: the server
    /// assigns those their wire id.
    pub id: Option<String>,
    /// Set where a request gave this call's arguments as a string that does not decode as JSON:
    /// `arguments` then holds that string. A decoded JSON string looks the same and is not one.
    pub arguments_not_json: bool,
}

/// Normalise a parsed tool-call arguments value into a JSON object, wrapping any non-object value
/// (array, number, bare string) in `{"value": ...}` so every [`ToolCall::arguments`] is an object.
fn ensure_object(val: Value) -> Value {
    match val {
        Value::Object(_) => val,
        other => {
            let mut m = serde_json::Map::new();
            m.insert("value".to_owned(), other);
            Value::Object(m)
        }
    }
}

/// Dialect-aware tool-call extraction — THE entry point consumers should use. Supported models
/// emit these tool-call dialects, per their GGUF chat templates:
/// - Hermes/Qwen3 JSON and the Qwen3.5/3.6 XML-parameter body, both inside `<tool_call>` tags
///   ([`parse_hermes_tool_calls`]);
/// - the gemma-4 / E2B / DiffusionGemma pipe-marker form `<|tool_call>call:NAME{..}<tool_call|>`
///   ([`parse_tool_calls`]);
/// - Llama-3.x's bare-JSON form: the template instructs `{"name": .., "parameters": {..}}` as
///   the WHOLE response, no markers at all.
///
/// The marked dialects are read in one pass, front to back, and calls come in the order written.
/// The opener that comes first owns its block, and no other is looked for inside it. An opener
/// that prose only names is text and owns nothing. A block that makes no call is text too, and
/// where its own end cannot be told, nothing after it is read. The objects a text opens with are
/// not looked into.
///
/// The bare-JSON form is tried only when no block wrote a call, and only counts when the
/// entire (trimmed) body is a single such object, so ordinary prose mentioning JSON is never
/// misparsed, and the object must name one of the declared `tools`: a JSON answer such as
/// `{"name": "Alice"}` is an answer. Callers gate on tools-present as before.
pub fn parse_any_tool_calls(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_any_tool_calls_traced::<()>(text, tools);
    (clean.text, calls)
}

/// [`parse_any_tool_calls`], with the clean text's [`Trace`] back to `text`.
pub fn parse_any_tool_calls_traced<O: Trace>(
    text: &str,
    tools: &ToolSchemas,
) -> (Traced<O>, Vec<ToolCall>) {
    let (clean, calls, _) = read_tool_calls(text, tools);
    (clean, calls)
}

/// What the body of a block of either dialect writes.
pub fn read_body(is_pipe: bool, body: &str, tools: &ToolSchemas) -> Body {
    if is_pipe {
        parse_pipe_body(body)
    } else {
        parse_hermes_body(body.trim(), tools).map_or(Body::Text, Body::Call)
    }
}

/// [`parse_any_tool_calls_traced`], and whether a block holds the rest of `text`, so that text
/// following it is not to be read for calls.
pub fn read_tool_calls<O: Trace>(
    text: &str,
    tools: &ToolSchemas,
) -> (Traced<O>, Vec<ToolCall>, bool) {
    let identity = O::identity(text.len());
    let (clean, calls, held) = remove_calls_traced(text, &identity, |is_pipe, body| {
        read_body(is_pipe, body, tools)
    });
    if !calls.is_empty() {
        return (clean, calls, held);
    }
    // The bare-JSON arm returns an EMPTY `clean` while the arm above preserves the
    // surrounding prose through its own `clean`. That asymmetry is deliberate, not an
    // oversight: the other dialects delimit the call with markers, so text outside the
    // markers is genuine assistant prose that must survive. Llama-3.x has no markers — its
    // template instructs the model to make the WHOLE response the JSON object, and
    // `parse_bare_json_call` only matches when the entire trimmed body is that object. So
    // by construction there is no surrounding text to preserve here: everything `text`
    // holds IS the call, and echoing it back as content would print the raw JSON to the
    // user on top of dispatching the call.
    if let Some(call) = parse_bare_json_call(text, tools) {
        return (Traced::default(), vec![call], false);
    }
    let lo = text.len() - text.trim_start().len();
    let hi = lo + text.trim().len();
    let mut trimmed = Traced::default();
    trimmed.push_from(text, &identity, lo..hi);
    (trimmed, Vec::new(), held)
}

/// Take out of `text` the blocks `call_of` makes a call of, reading it as
/// [`parse_any_tool_calls`] says ([`CallBlocks::read`]). The last value says whether a block
/// holds the rest of `text`.
fn remove_calls_traced<O: Trace>(
    text: &str,
    origin: &O,
    call_of: impl FnMut(bool, &str) -> Body,
) -> (Traced<O>, Vec<ToolCall>, bool) {
    let mut calls = Vec::new();
    let mut spans = Vec::new();
    let (from, unclosed) = reading_start(text);
    let (_, held) = CallBlocks::new(text).read(from, call_of, |at, found| {
        if let Found::Call(call, end) = found {
            calls.push(call);
            spans.push((at, end));
        }
        ControlFlow::Continue(())
    });
    (
        remove_spans_traced(text, origin, spans),
        calls,
        unclosed || held,
    )
}

/// Llama-3.x dialect: the whole body is one JSON object `{"name": .., "parameters"|"arguments":
/// {..}}` (the template literally instructs 'respond with JSON for a function call' in exactly
/// this format). Anything else — prose, JSON missing "name", arrays, or a `name` that is not one
/// of the declared `tools` — is not a call.
pub fn parse_bare_json_call(text: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    let t = text.trim();
    if !t.starts_with('{') || !t.ends_with('}') {
        return None;
    }
    let v: Value = serde_json::from_str(t).ok()?;
    let name = v.get("name")?.as_str()?.to_owned();
    if !tools.declares(&name) {
        return None;
    }
    let arguments = match v.get("parameters").or_else(|| v.get("arguments")) {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(Value::String(s)) => {
            ensure_object(serde_json::from_str(s).unwrap_or(Value::String(s.clone())))
        }
        None => Value::Object(serde_json::Map::new()),
        Some(_) => return None,
    };
    Some(ToolCall {
        name,
        arguments,
        id: None,
        arguments_not_json: false,
    })
}

#[cfg(test)]
#[path = "tools_tests.rs"]
mod tests;
