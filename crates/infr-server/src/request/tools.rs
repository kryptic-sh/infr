//! The checks on a request's `tools` and `tool_choice`.

use super::*;

/// Parse OpenAI `tool_choice` into a typed [`ToolChoice`]: `"auto"`, `"required"` and `"none"`
/// become the policy variants, and `{"type":"function","function":{"name":N}}` becomes
/// [`ToolChoice::Function`].
///
/// The caller has already handled ABSENT/`null` (that is "no choice" → `None` at the call site).
/// This function is only reached for a PRESENT value, so an unknown string, an object that lacks a
/// usable `function.name`, or any non-string/non-object shape is a MALFORMED request and is a `400`
/// ([`ParamError`]), NOT a silent downgrade to `"auto"`.
pub fn parse_tool_choice(v: &serde_json::Value) -> Result<ToolChoice, ParamError> {
    match v {
        serde_json::Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(ParamError {
                param: "tool_choice",
                message: format!(
                    "tool_choice must be \"auto\"/\"required\"/\"none\" or a function object, \
                     got {other:?}"
                ),
            }),
        },
        serde_json::Value::Object(_) => v
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| ToolChoice::Function(s.to_owned()))
            .ok_or_else(|| ParamError {
                param: "tool_choice",
                message: "tool_choice object must have a non-empty string `function.name`".into(),
            }),
        _ => Err(ParamError {
            param: "tool_choice",
            message: "tool_choice must be \"auto\"/\"required\"/\"none\" or a function object"
                .into(),
        }),
    }
}

/// The request's `tools`, if any, are an array of function tools each with a string
/// `function.name` — the one field every use of a tool reads — and, as llama-server asks
/// (`common_chat_tools_parse_oaicompat`), `type: "function"`, a `description` that is a string
/// where given (a `null` one is not given) and a `defer_loading` that is a boolean where given.
/// A malformed tool is the request's fault, refused here as a `400` naming `tools` rather than
/// failing a grammar build later.
pub fn validate_tools(tools: Option<&serde_json::Value>) -> Result<(), ParamError> {
    let bad = |message: String| ParamError {
        param: "tools",
        message,
    };
    let tools = match tools {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => return Err(bad("tools must be an array".into())),
    };
    for (i, t) in tools.iter().enumerate() {
        if t.get("function")
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .is_none()
        {
            return Err(bad(format!(
                "tools[{i}] has no non-empty string `function.name`"
            )));
        }
        if t.get("type").and_then(serde_json::Value::as_str) != Some("function") {
            return Err(bad(format!("tools[{i}].type must be \"function\"")));
        }
        let function = &t["function"];
        // A `null` is read as absent, which llama-server refuses: clients send it for a tool
        // without a description (goose does), and the other routes take it.
        if function
            .get("description")
            .is_some_and(|d| !d.is_string() && !d.is_null())
        {
            return Err(bad(format!(
                "tools[{i}].function.description must be a string"
            )));
        }
        let defer = function
            .get("defer_loading")
            .or_else(|| t.get("defer_loading"));
        if defer.is_some_and(|d| !d.is_boolean()) {
            return Err(bad(format!("tools[{i}].defer_loading must be a boolean")));
        }
    }
    Ok(())
}

/// Cross-check a parsed `tool_choice` against the request's `tools`, which [`parse_tool_choice`]
/// cannot do on its own — it never sees `tools`.
///
/// Without this, both of these would produce ordinary unconstrained assistant text.
/// `OaiRenderer::tool_constraint` returns `Ok(None)` the moment `tools` is absent, without ever
/// looking at `tool_choice`, and `run_chat` reads that `None` as "no constraint wanted":
///
/// - **A forced choice with no `tools`.** `"tool_choice":"required"` and no tools is a request the
///   server cannot honour — there is nothing to call — so it is a 400 rather than a silent
///   downgrade to free text. `"none"` is exempt: it asks for no tool call, which is satisfiable
///   with no tools, and `"auto"` means "your discretion".
/// - **A name that is not in `tools`.** A misspelled function name reached the generator as a
///   forced choice and then vanished. With `tools` present it is worse than nothing: the name
///   filter behind `OaiRenderer::tool_constraint` yields an empty array and
///   `forced_tool_call_grammar` builds `{"anyOf": []}`, a grammar that matches no output at all.
///
/// Same policy as the existing malformed-object 400s: a forced tool call the server cannot deliver
/// is an error, never a quiet fallback to "auto".
pub fn validate_tool_choice(
    tool_choice: Option<&ToolChoice>,
    tools: Option<&serde_json::Value>,
) -> Result<(), ParamError> {
    let forced_name = match tool_choice {
        None | Some(ToolChoice::Auto | ToolChoice::None) => return Ok(()),
        Some(ToolChoice::Required) => None,
        Some(ToolChoice::Function(name) | ToolChoice::Custom(name)) => Some(name.as_str()),
    };
    // `tools` may be absent, `null`, or an empty array — all "no tools offered".
    let names: Vec<&str> = tools
        .and_then(|t| t.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("function")?.get("name")?.as_str())
        .collect();
    if names.is_empty() {
        let label = forced_name.unwrap_or("required");
        return Err(ParamError {
            param: "tool_choice",
            message: format!(
                "tool_choice {label:?} requires a non-empty `tools` array; none was supplied"
            ),
        });
    }
    if let Some(name) = forced_name
        && !names.contains(&name)
    {
        return Err(ParamError {
            param: "tool_choice",
            message: format!(
                "tool_choice {name:?} names no tool in `tools` (have: {})",
                names.join(", ")
            ),
        });
    }
    Ok(())
}
