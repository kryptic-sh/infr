//! `instructions` and `input` items mapped to [`ChatMessage`] turns for template rendering.

use infr_chat::{ChatMessage, ToolCall};
use serde_json::{Map, Value};

use super::{INPUT_FIELD, reasoning};
use crate::oai::decode_arguments;
use crate::{ParamError, unsupported::short_name};

const ROLES: [&str; 4] = ["system", "developer", "user", "assistant"];

fn fault(message: String) -> ParamError {
    ParamError {
        param: INPUT_FIELD,
        message,
    }
}

#[derive(Default)]
struct AssistantTurn {
    has_message: bool,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

impl AssistantTurn {
    fn flush(&mut self, out: &mut Vec<ChatMessage>) {
        let has_content = self.has_message
            || !self.content.is_empty()
            || !self.reasoning.is_empty()
            || !self.tool_calls.is_empty();
        if !has_content {
            return;
        }
        out.push(ChatMessage {
            role: "assistant".into(),
            content: std::mem::take(&mut self.content),
            reasoning_content: (!self.reasoning.is_empty())
                .then(|| std::mem::take(&mut self.reasoning)),
            tool_calls: (!self.tool_calls.is_empty()).then(|| std::mem::take(&mut self.tool_calls)),
            ..ChatMessage::default()
        });
        self.has_message = false;
    }

    fn push_text(&mut self, text: &str) {
        self.has_message = true;
        append_line(&mut self.content, text);
    }

    fn push_reasoning(&mut self, text: &str) {
        append_line(&mut self.reasoning, text);
    }
}

fn append_line(into: &mut String, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if !into.is_empty() {
        into.push('\n');
    }
    into.push_str(piece);
}

/// Convert `instructions` and `input` into the engine's [`ChatMessage`] sequence.
///
/// Consecutive assistant items (`reasoning`, assistant `message`, `function_call`,
/// `custom_tool_call`) are folded into a single assistant [`ChatMessage`] so chat templates
/// render tool loops identically to `/v1/chat/completions`.
///
/// # Errors
///
/// Names `"instructions"` or `"input"` for malformed items or unsupported inputs (including images).
pub(super) fn history(
    instructions: Option<&Value>,
    input: Option<&Value>,
) -> Result<Vec<ChatMessage>, ParamError> {
    let mut out = Vec::new();
    match instructions {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            if !s.is_empty() {
                out.push(plain_message("system", s.clone()));
            }
        }
        Some(_) => {
            return Err(ParamError {
                param: "instructions",
                message: "instructions: must be a string".into(),
            });
        }
    }
    match input {
        None | Some(Value::Null) => return Err(fault("input: field required".into())),
        Some(Value::String(s)) => out.push(plain_message("user", s.clone())),
        Some(Value::Array(items)) => read_items(items, &mut out)?,
        Some(_) => {
            return Err(fault(
                "input: must be a string or an array of input items".into(),
            ));
        }
    }
    if out.is_empty() {
        return Err(fault("input must contain at least one message".into()));
    }
    Ok(out)
}

fn read_items(items: &[Value], out: &mut Vec<ChatMessage>) -> Result<(), ParamError> {
    if items.is_empty() {
        return Err(fault("input must contain at least one item".into()));
    }
    let mut assistant = AssistantTurn::default();
    for (i, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(fault(format!("input[{i}]: must be an object")));
        };
        let kind = match obj.get("type") {
            None | Some(Value::Null) => "message",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return Err(fault(format!("input[{i}].type: must be a string"))),
        };
        match kind {
            "message" => read_message_item(i, obj, &mut assistant, out)?,
            "function_call" => assistant.tool_calls.push(read_function_call(i, obj)?),
            "custom_tool_call" => assistant.tool_calls.push(read_custom_tool_call(i, obj)?),
            "function_call_output" | "custom_tool_call_output" => {
                assistant.flush(out);
                out.push(read_tool_output(i, obj)?);
            }
            "reasoning" => {
                if let Some(text) = read_reasoning_item(i, obj)? {
                    assistant.push_reasoning(&text);
                }
            }
            "item_reference" => {
                return Err(fault(format!(
                    "input[{i}].type: `item_reference` is not supported by this server"
                )));
            }
            other => {
                return Err(fault(format!(
                    "input[{i}].type: `{}` is not supported by this server",
                    short_name(other)
                )));
            }
        }
    }
    assistant.flush(out);
    Ok(())
}

fn read_message_item(
    i: usize,
    obj: &Map<String, Value>,
    assistant: &mut AssistantTurn,
    out: &mut Vec<ChatMessage>,
) -> Result<(), ParamError> {
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .filter(|r| ROLES.contains(r))
        .ok_or_else(|| {
            let got = obj.get("role").and_then(Value::as_str).map(short_name);
            match got {
                Some(r) => fault(format!(
                    "input[{i}].role: unknown role {r:?}; expected one of {}",
                    ROLES.join(", ")
                )),
                None => fault(format!(
                    "input[{i}].role: must be one of {}",
                    ROLES.join(", ")
                )),
            }
        })?;
    let text = flatten_message_content(i, role, obj.get("content"))?;
    if role == "assistant" {
        assistant.push_text(&text);
    } else {
        assistant.flush(out);
        out.push(plain_message(role, text));
    }
    Ok(())
}

fn flatten_message_content(
    i: usize,
    role: &str,
    content: Option<&Value>,
) -> Result<String, ParamError> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => flatten_parts(&format!("input[{i}].content"), role, parts),
        Some(_) => Err(fault(format!(
            "input[{i}].content: must be a string or an array of content parts"
        ))),
    }
}

fn flatten_parts(path: &str, role: &str, parts: &[Value]) -> Result<String, ParamError> {
    let mut out = String::new();
    for (j, part) in parts.iter().enumerate() {
        let Some(kind) = part.get("type").and_then(Value::as_str) else {
            return Err(fault(format!(
                "{path}[{j}].type: a content part needs a string `type`"
            )));
        };
        let field = match kind {
            "input_text" | "output_text" | "text" => "text",
            "refusal" if role == "assistant" => "refusal",
            other => {
                return Err(fault(format!(
                    "a `{}` content part is not supported yet",
                    short_name(other)
                )));
            }
        };
        let text = part
            .get(field)
            .and_then(Value::as_str)
            .ok_or_else(|| fault(format!("{path}[{j}].{field}: must be a string")))?;
        out.push_str(text);
    }
    Ok(out)
}

fn read_function_call(i: usize, obj: &Map<String, Value>) -> Result<ToolCall, ParamError> {
    let call_id = non_empty_field(obj, "call_id", &format!("input[{i}].call_id"))?;
    let name = non_empty_field(obj, "name", &format!("input[{i}].name"))?;
    let (arguments, arguments_not_json) = match obj.get("arguments") {
        None | Some(Value::Null) => (Value::Object(Map::new()), false),
        Some(Value::String(s)) => decode_arguments(s),
        Some(other @ Value::Object(_)) => (other.clone(), false),
        Some(_) => {
            return Err(fault(format!(
                "input[{i}].arguments: must be a JSON string"
            )));
        }
    };
    Ok(ToolCall {
        name,
        arguments,
        id: Some(call_id),
        arguments_not_json,
    })
}

fn read_custom_tool_call(i: usize, obj: &Map<String, Value>) -> Result<ToolCall, ParamError> {
    let call_id = non_empty_field(obj, "call_id", &format!("input[{i}].call_id"))?;
    let name = non_empty_field(obj, "name", &format!("input[{i}].name"))?;
    let input = match obj.get("input") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => {
            return Err(fault(format!("input[{i}].input: must be a string")));
        }
    };
    Ok(ToolCall {
        name,
        arguments: Value::Object(Map::from_iter([("input".to_owned(), Value::String(input))])),
        id: Some(call_id),
        arguments_not_json: false,
    })
}

fn read_tool_output(i: usize, obj: &Map<String, Value>) -> Result<ChatMessage, ParamError> {
    let call_id = non_empty_field(obj, "call_id", &format!("input[{i}].call_id"))?;
    let content = match obj.get("output") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => flatten_parts(&format!("input[{i}].output"), "user", parts)?,
        Some(_) => {
            return Err(fault(format!(
                "input[{i}].output: must be a string or an array of content parts"
            )));
        }
    };
    Ok(ChatMessage {
        role: "tool".into(),
        content,
        tool_call_id: Some(call_id),
        ..ChatMessage::default()
    })
}

fn read_reasoning_item(i: usize, obj: &Map<String, Value>) -> Result<Option<String>, ParamError> {
    if let Some(enc) = obj.get("encrypted_content").filter(|v| !v.is_null()) {
        let Some(encoded) = enc.as_str() else {
            return Err(fault(format!(
                "input[{i}].encrypted_content: must be a string"
            )));
        };
        if let Some(decoded) =
            reasoning::decode(encoded).map_err(|msg| fault(format!("input[{i}].{msg}")))?
        {
            return Ok(Some(decoded));
        }
    }
    let Some(parts) = obj.get("content").and_then(Value::as_array) else {
        return Ok(None);
    };
    let mut text = String::new();
    for part in parts {
        let Some(kind) = part.get("type").and_then(Value::as_str) else {
            continue;
        };
        if matches!(kind, "reasoning_text" | "text")
            && let Some(piece) = part.get("text").and_then(Value::as_str)
        {
            text.push_str(piece);
        }
    }
    Ok((!text.is_empty()).then_some(text))
}

fn non_empty_field(obj: &Map<String, Value>, key: &str, path: &str) -> Result<String, ParamError> {
    obj.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| fault(format!("{path}: must be a non-empty string")))
}

fn plain_message(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content,
        ..ChatMessage::default()
    }
}
