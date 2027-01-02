//! The XML-parameter body of a `<tool_call>` block, `<function=NAME>`,
//! and the typing of its values.

use serde_json::Value;

use super::ToolCall;
use crate::tool_schemas::{ParamTypes, ToolSchemas};

pub(super) const PARAM_OPEN: &str = "<parameter=";
pub(super) const PARAM_CLOSE: &str = "</parameter>";

/// The XML-parameter dialect: `<function=NAME>`, zero or more
/// `<parameter=KEY>\nVALUE\n</parameter>` blocks (values may span lines), then an optional
/// `</function>`. Whitespace may surround each piece.
/// Each value is typed by the parameter's declared kinds in `tools` ([`coerce_xml_value`]), as
/// llama.cpp's qwen3-coder parser types it: a parameter declared a string stays the literal text.
///
/// A block that does not parse completely is `None` (not a call), so it is shown: a parameter
/// with no closing `</parameter>`, a compact value (one not starting with a newline) that
/// contains another `<parameter=` opener, or any text other than whitespace around the
/// parameters (a `</function>` aside, and only at the end). A newline-framed value is read as
/// [`framed_value_end`] says and may contain these tags.
pub(super) fn parse_xml_function_body(body: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    let body = body.trim();
    let rest = body.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut rest = rest[name_end + 1..].trim_start();
    while let Some(after) = rest.strip_prefix(PARAM_OPEN) {
        let key_end = after.find('>')?;
        let key = after[..key_end].trim().to_owned();
        let val_area = &after[key_end + 1..];
        let (raw, after_value) = match framed_value_end(val_area, &name, tools) {
            Some(end) => (&val_area[..end.value_end], &val_area[end.rest_start..]),
            None => {
                let vend = val_area.find(PARAM_CLOSE)?;
                let raw = &val_area[..vend];
                if raw.contains(PARAM_OPEN) {
                    return None;
                }
                (raw, &val_area[vend + PARAM_CLOSE.len()..])
            }
        };
        let value = coerce_xml_value(raw, tools.param_types(&name, &key));
        args.insert(key, value);
        rest = after_value.trim_start();
    }
    let tail = rest.strip_prefix("</function>").unwrap_or(rest);
    if !tail.trim().is_empty() {
        return None;
    }
    Some(ToolCall {
        name,
        arguments: Value::Object(args),
        id: None,
        arguments_not_json: false,
    })
}

/// Where a newline-framed parameter value ends: `value_end` is just past the newline before the
/// closing tag (the framing newline stays in the value, as [`coerce_xml_value`] expects) and
/// `rest_start` just past `</parameter>`.
struct FramedEnd {
    value_end: usize,
    rest_start: usize,
}

/// The end of a value area that starts with `\n`, close to llama.cpp's qwen3-coder parser: at the
/// first `\n</parameter>` followed, after any whitespace, by the next `<parameter=`, a
/// `</function>` or the end of the text. When `tool` declares parameters in `tools`, only a
/// `<parameter=NAME>` whose `NAME` is declared for `tool` counts as the next parameter; an
/// undeclared name stays inside the value. Such a value may mention `<parameter=` or a
/// `</parameter>` that no newline precedes. `None` when the area is not framed or never closes
/// that way, leaving the compact rules to the caller.
fn framed_value_end(val_area: &str, tool: &str, tools: &ToolSchemas) -> Option<FramedEnd> {
    const FRAMED_CLOSE: &str = "\n</parameter>";
    if !val_area.starts_with('\n') {
        return None;
    }
    let mut from = 0;
    while let Some(i) = val_area[from..].find(FRAMED_CLOSE) {
        let close = from + i;
        let rest_start = close + FRAMED_CLOSE.len();
        let after = &val_area[rest_start..];
        let after_ws = after.trim_start();
        if after_ws.is_empty()
            || is_next_param(after_ws, tool, tools)
            || after_ws.starts_with("</function>")
        {
            return Some(FramedEnd {
                value_end: close + 1,
                rest_start,
            });
        }
        from = close + 1;
    }
    None
}

/// Does `after_ws` open the next parameter of `tool`? When `tool` declares parameters in `tools`,
/// only a declared parameter name closes the current framed value; when `tool` is undeclared or
/// declares no parameters, any `<parameter=` opener does.
fn is_next_param(after_ws: &str, tool: &str, tools: &ToolSchemas) -> bool {
    let Some(after_open) = after_ws.strip_prefix(PARAM_OPEN) else {
        return false;
    };
    if !tools.has_params(tool) {
        return true;
    }
    let Some(key_end) = after_open.find('>') else {
        return false;
    };
    tools.declares_param(tool, after_open[..key_end].trim())
}

/// One XML parameter's value, typed by the kinds its schema declares (`types`; `None` when the
/// tool or parameter is not declared). `raw` is the text between the parameter tags, framing
/// newlines included.
///
/// - undeclared, or an empty set (a `$ref` cycle): JSON when it parses, else the trimmed text;
/// - string only: the literal text, never parsed, with one framing newline stripped at each end
///   so a file's indentation and trailing blank lines survive;
/// - no string: JSON when it parses, else the trimmed text (llama.cpp would fail the call here);
/// - string and others: JSON only when it parses to a declared kind, else the literal text.
fn coerce_xml_value(raw: &str, types: Option<ParamTypes>) -> Value {
    let trimmed = raw.trim();
    let parsed = || serde_json::from_str::<Value>(trimmed);
    let literal = || {
        let text = raw.strip_prefix('\n').unwrap_or(raw);
        Value::String(text.strip_suffix('\n').unwrap_or(text).to_owned())
    };
    match types {
        Some(t) if t.is_only_string() => literal(),
        Some(t) if t.has(ParamTypes::STRING) => match parsed() {
            Ok(v) if !v.is_string() && t.admits(&v) => v,
            _ => literal(),
        },
        _ => parsed().unwrap_or_else(|_| Value::String(trimmed.to_owned())),
    }
}
