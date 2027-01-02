//! `<tool_call>` blocks (Hermes, Qwen) and their JSON body.

use serde_json::Value;

use super::xml::parse_xml_function_body;
use super::{Body, ToolCall, ensure_object, read_body, remove_calls_traced};
use crate::tool_schemas::ToolSchemas;

pub const HERMES_OPEN: &str = "<tool_call>";
pub const HERMES_CLOSE: &str = "</tool_call>";

/// Parse the Hermes / Qwen tool-call format — `<tool_call>{"name":..,"arguments":{..}}</tool_call>`
/// (the format Qwen3 and most OSS function-calling models emit, and what the GGUF chat templates
/// render). Returns `(clean, calls)`: `clean` is the text with every block that parsed removed;
/// `calls` the parsed invocations. The body is real JSON, so it's parsed with serde (no hand-rolled
/// scanner); `arguments` (or `parameters` when `arguments` is absent) is accepted as either an
/// object or an embedded JSON string and normalised to a JSON object (non-object values wrap in
/// `{"value": ...}`, matching [`parse_tool_calls`](super::parse_tool_calls)).
///
/// A block that does not become a call stays in `clean` verbatim — one whose body parses as
/// neither dialect, and an unterminated `<tool_call>` (the turn hit the token budget mid-call).
/// Every block is either a call or shown, so a call the model got wrong is visible rather than
/// silently lost; the same rule [`parse_tool_calls`](super::parse_tool_calls) applies
/// to the pipe-marker dialect. Nothing is
/// trimmed, and the text either side of a removed block keeps its own whitespace — except that
/// whitespace on both sides of it leaves one gap, not two: the side holding a line break, so a
/// call on its own line does not join the paragraphs around it, and otherwise one space, so
/// `A <call> B` reads `A B`.
///
/// `tools` types the XML dialect's parameters: one the tool's schema declares a string stays the
/// literal text, as in llama.cpp's qwen3-coder parser.
///
/// Blocks of both dialects are found front to back, as [`parse_any_tool_calls`] says, so that a
/// `<tool_call>` inside a `<|tool_call>` block is that block's text.
///
/// [`parse_any_tool_calls`]: super::parse_any_tool_calls
pub fn parse_hermes_tool_calls(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let (clean, calls, _) = remove_calls_traced(text, &(), |is_pipe, body| {
        if is_pipe {
            Body::Text
        } else {
            read_body(is_pipe, body, tools)
        }
    });
    (clean.text, calls)
}

/// Parse one `<tool_call>` body into a [`ToolCall`]. Two body dialects exist in the wild:
/// - Hermes/Qwen3 JSON: `{"name":..,"arguments":..}` (accepting `"parameters"` when `"arguments"`
///   is absent; tolerated as a nested object or an embedded JSON string, normalised to an object);
/// - the XML-parameter format Qwen3.5/3.6-class templates mandate (llama.cpp's "qwen3-coder"
///   handler): `<function=NAME><parameter=KEY>VALUE</parameter>…</function>` — the model follows
///   its template, so reading only JSON bodies would lose these calls.
pub(super) fn parse_hermes_body(body: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        let name = v
            .get("name")?
            .as_str()
            .filter(|s| !s.is_empty())?
            .to_owned();
        let raw_args = match v.get("arguments").or_else(|| v.get("parameters")) {
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
            Some(other) => other.clone(),
            None => Value::Object(serde_json::Map::new()),
        };
        let arguments = ensure_object(raw_args);
        return Some(ToolCall {
            name,
            arguments,
            id: None,
            arguments_not_json: false,
        });
    }
    parse_xml_function_body(body, tools)
}
