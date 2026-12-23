//! `<tool_call>` blocks (Hermes, Qwen) and their JSON body.

use serde_json::Value;

use super::trace::{remove_spans_traced, Trace, Traced};
use super::xml::parse_xml_function_body;
use super::{ensure_object, ToolCall};
use crate::tool_schemas::ToolSchemas;

pub(crate) const HERMES_OPEN: &str = "<tool_call>";
pub(crate) const HERMES_CLOSE: &str = "</tool_call>";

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
pub fn parse_hermes_tool_calls(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_hermes_tool_calls_traced(text, &(), tools);
    (clean.text, calls)
}

/// [`parse_hermes_tool_calls`], carrying `origin` (the trace of `text`) along to the clean text.
pub(super) fn parse_hermes_tool_calls_traced<O: Trace>(
    text: &str,
    origin: &O,
    tools: &ToolSchemas,
) -> (Traced<O>, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut from = 0usize;
    while let Some(open) = text[from..].find(HERMES_OPEN) {
        let open_abs = from + open;
        let body_start = open_abs + HERMES_OPEN.len();
        let Some(close_rel) = text[body_start..].find(HERMES_CLOSE) else {
            // Unterminated opener: no call, so it stays.
            break;
        };
        let body = text[body_start..body_start + close_rel].trim();
        let close_abs = body_start + close_rel + HERMES_CLOSE.len();
        from = close_abs;
        if let Some(call) = parse_hermes_body(body, tools) {
            calls.push(call);
            spans.push((open_abs, close_abs));
        }
    }
    (remove_spans_traced(text, origin, spans), calls)
}

/// Parse one `<tool_call>` body into a [`ToolCall`]. Two body dialects exist in the wild:
/// - Hermes/Qwen3 JSON: `{"name":..,"arguments":..}` (accepting `"parameters"` when `"arguments"`
///   is absent; tolerated as a nested object or an embedded JSON string, normalised to an object);
/// - the XML-parameter format Qwen3.5/3.6-class templates mandate (llama.cpp's "qwen3-coder"
///   handler): `<function=NAME><parameter=KEY>VALUE</parameter>…</function>` — the model follows
///   its template, so a JSON-only parser silently DROPPED these calls (empty serve replies with
///   `finish_reason:"stop"`, found via hrdr against Qwen3.6-27B).
fn parse_hermes_body(body: &str, tools: &ToolSchemas) -> Option<ToolCall> {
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
        });
    }
    parse_xml_function_body(body, tools)
}
