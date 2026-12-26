//! Parsing model OUTPUT back into tool calls, whatever dialect wrote them. Pure logic, no IO.

mod blocks;
mod hermes;
mod pipe;
mod trace;
mod xml;

use serde_json::Value;

use crate::tool_schemas::ToolSchemas;

pub use blocks::CallBlocks;
pub use hermes::parse_hermes_tool_calls;
pub use hermes::{HERMES_CLOSE, HERMES_OPEN};
pub use pipe::parse_tool_calls;
pub use pipe::{PipeEnd, TC_CLOSE, TC_OPEN, pipe_block_end};
pub use trace::{Origins, Traced};

use hermes::parse_hermes_tool_calls_traced;
use pipe::parse_tool_calls_traced;
use trace::Trace;

/// OpenAI `tool_choice`: a policy (`"auto"`, `"none"`, `"required"`) or a specific function
/// chosen by name (`{"type":"function","function":{"name":..}}`). Kept as an enum rather than a
/// raw string so a function literally named `"auto"`, `"none"`, or `"required"` stays distinct
/// from the policies.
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
/// The marked dialects are all parsed, the pipe form from what the Hermes pass left, so a
/// reply mixing them fires every call (Hermes calls first) instead of showing the other dialect's
/// markup. The bare-JSON form is tried only when neither found a call, and only counts when the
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
    let identity = O::identity(text.len());
    let (clean, mut calls) = parse_hermes_tool_calls_traced(text, &identity, tools);
    let (clean, pipe) = parse_tool_calls_traced(&clean.text, &clean.origin);
    calls.extend(pipe);
    if !calls.is_empty() {
        return (clean, calls);
    }
    // The bare-JSON arm returns an EMPTY `clean` while the arms above preserve the
    // surrounding prose through their own `clean`. That asymmetry is deliberate, not an
    // oversight: the other dialects delimit the call with markers, so text outside the
    // markers is genuine assistant prose that must survive. Llama-3.x has no markers — its
    // template instructs the model to make the WHOLE response the JSON object, and
    // `parse_bare_json_call` only matches when the entire trimmed body is that object. So
    // by construction there is no surrounding text to preserve here: everything `text`
    // holds IS the call, and echoing it back as content would print the raw JSON to the
    // user on top of dispatching the call.
    if let Some(call) = parse_bare_json_call(text, tools) {
        return (Traced::default(), vec![call]);
    }
    let lo = text.len() - text.trim_start().len();
    let hi = lo + text.trim().len();
    let mut trimmed = Traced::default();
    trimmed.push_from(text, &identity, lo..hi);
    (trimmed, Vec::new())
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
    })
}

#[cfg(test)]
#[path = "tools_tests.rs"]
mod tests;
