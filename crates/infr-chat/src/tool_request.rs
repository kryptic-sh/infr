//! A request's tool data as llama-server hands it to a chat template: the rebuilt tool block, and
//! the refusal of tool-call arguments that are not JSON (`common/chat.cpp` of llama.cpp).

use std::sync::LazyLock;
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::probe;
use crate::template::render_probe_of;
use crate::{ChatMessage, RenderError, ThinkingVars};

/// The argument name and value the probe's tool call carries, unlike anything a template writes
/// by itself.
const ARGUMENT: (&str, &str) = ("infr_probe_argument", "infr-probe-value");

static OBJECT_ARGUMENTS_CACHE: LazyLock<probe::Cache<bool>> = LazyLock::new(Default::default);

/// `tools` as llama.cpp's `common_chat_tools_parse_oaicompat` and
/// `common_chat_tools_to_json_oaicompat` rebuild them, so that a template renders the same prompt
/// as under llama-server: `{type, function: {name, description, parameters}}` in that order, an
/// absent or `null` description empty, absent parameters `{}`, every other key dropped but a true
/// `defer_loading`. No tools (an empty array) is `null`.
///
/// An entry without a `function` is handed on as it is: serve refuses it before this.
pub fn tool_block(tools: &Value) -> Value {
    let Value::Array(tools) = tools else {
        return tools.clone();
    };
    if tools.is_empty() {
        return Value::Null;
    }
    Value::Array(tools.iter().map(rebuilt).collect())
}

fn rebuilt(tool: &Value) -> Value {
    let Some(given) = tool.get("function") else {
        return tool.clone();
    };
    let mut function = Map::new();
    if let Some(name) = given.get("name") {
        function.insert("name".into(), name.clone());
    }
    // A `null` description counts as absent, which llama-server refuses.
    function.insert(
        "description".into(),
        given
            .get("description")
            .filter(|d| !d.is_null())
            .cloned()
            .unwrap_or_else(|| "".into()),
    );
    function.insert(
        "parameters".into(),
        given
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({})),
    );
    // The function's own flag wins over the one beside `type`.
    let deferred = given
        .get("defer_loading")
        .or_else(|| tool.get("defer_loading"));
    if deferred == Some(&Value::Bool(true)) {
        function.insert("defer_loading".into(), true.into());
    }
    json!({"type": "function", "function": function})
}

/// Refuse a replayed tool call whose `arguments` are not JSON where `template` takes them as an
/// object, as llama.cpp's `func_args_not_string` does. The request's parser says which those are
/// ([`ToolCall::arguments_not_json`](crate::ToolCall::arguments_not_json)).
///
/// # Errors
///
/// A [`RenderError`] that reads as the template's own refusal, so a server answers it as the
/// request's fault.
pub fn refuse_text_arguments(template: &str, messages: &[ChatMessage]) -> Result<(), RenderError> {
    let text_call = messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .find(|call| call.arguments_not_json);
    match text_call {
        Some(call) if takes_object_arguments(template) == Some(true) => {
            let message = format!(
                "the arguments of the tool call to `{}` are not JSON, and the chat template takes \
                 an object",
                call.name
            );
            Err(RenderError {
                message: message.clone(),
                raised: Some(message),
                transient: false,
            })
        }
        _ => Ok(()),
    }
}

/// Whether `template` writes an argument of a tool call given as an object, probed once and kept
/// (llama.cpp's `supports_object_arguments`). `None` when the probe did not finish: the template
/// refused the probe's exchange, or a render got no answer in time.
fn takes_object_arguments(template: &str) -> Option<bool> {
    let vars = ThinkingVars::flag(true);
    probe::cached(
        &OBJECT_ARGUMENTS_CACHE,
        template,
        Instant::now(),
        |(), deadline| render_probe_of(template, exchange(), probe_tools(), vars, deadline),
        |render| render(()).map(|prompt| prompt.contains(ARGUMENT.1)),
    )
}

/// One tool call, with object arguments, and its result.
fn exchange() -> Vec<Value> {
    // Nine alphanumerics, the only id Mistral's templates accept.
    let id = "inFrPr0b3";
    vec![
        json!({"role": "user", "content": "infr-probe-question"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": id,
                "type": "function",
                "function": {"name": "infr_probe_tool", "arguments": {ARGUMENT.0: ARGUMENT.1}},
            }],
        }),
        json!({"role": "tool", "tool_call_id": id, "content": "infr-probe-result"}),
    ]
}

/// The tool the probe's call is to, for a template that reads calls only with tools declared.
fn probe_tools() -> Value {
    json!([{"type": "function", "function": {
        "name": "infr_probe_tool",
        "description": "",
        "parameters": {"type": "object", "properties": {ARGUMENT.0: {"type": "string"}}},
    }}])
}

#[cfg(test)]
#[path = "tool_request_tests.rs"]
mod tests;
