//! `tools` and `tool_choice` as the chat route's: the same `tools` array, choice and one-call
//! rule, so one grammar and one template render serve both APIs.

use serde_json::{Map, Value, json};

use crate::{
    ParamError, ToolChoice, request::validate_tool_choice, request::validate_tools,
    unsupported::short_name,
};

pub(super) struct Tools {
    /// An OpenAI `tools` array.
    pub tools: Option<Value>,
    pub choice: Option<ToolChoice>,
    /// `disable_parallel_tool_use`.
    pub single_call: bool,
}

fn tools_fault(message: String) -> ParamError {
    ParamError {
        param: "tools",
        message,
    }
}

fn choice_fault(message: String) -> ParamError {
    ParamError {
        param: "tool_choice",
        message,
    }
}

/// Read the request's `tools` and `tool_choice`.
///
/// # Errors
///
/// A tool that is not a client tool with a name and an input schema, or a choice this server
/// cannot honour.
pub(super) fn parse(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Tools, ParamError> {
    let tools = match tools {
        None | Some(Value::Null) => None,
        Some(Value::Array(tools)) => Some(Value::Array(
            tools
                .iter()
                .enumerate()
                .map(|(i, tool)| function_tool(i, tool))
                .collect::<Result<_, _>>()?,
        )),
        Some(_) => return Err(tools_fault("tools: must be an array".into())),
    };
    validate_tools(tools.as_ref())?;
    let (choice, single_call) = parse_choice(tool_choice)?;
    validate_tool_choice(choice.as_ref(), tools.as_ref()).map_err(|mut e| {
        // The shared check speaks of OpenAI's `required`, which is `any` here.
        if choice == Some(ToolChoice::Required) {
            e.message = e.message.replace("\"required\"", "\"any\"");
        }
        e
    })?;
    Ok(Tools {
        tools,
        choice,
        single_call,
    })
}

/// A client tool as an OpenAI function tool. A tool with a `type` of its own is one the API
/// runs or defines itself, which this server does not have.
fn function_tool(i: usize, tool: &Value) -> Result<Value, ParamError> {
    match tool.get("type") {
        None | Some(Value::Null) => {}
        Some(Value::String(kind)) if kind == "custom" => {}
        Some(kind) => {
            let kind = kind.as_str().map_or_else(String::new, short_name);
            return Err(tools_fault(format!(
                "tools.{i}.type: the `{kind}` tool is not supported by this server, only tools \
                 with a name and an input_schema"
            )));
        }
    }
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| tools_fault(format!("tools.{i}.name: must be a non-empty string")))?;
    let schema = tool
        .get("input_schema")
        .filter(|s| s.is_object())
        .ok_or_else(|| tools_fault(format!("tools.{i}.input_schema: must be an object")))?;
    let mut function = Map::new();
    function.insert("name".into(), name.into());
    match tool.get("description") {
        None | Some(Value::Null) => {}
        Some(Value::String(d)) => {
            function.insert("description".into(), d.clone().into());
        }
        Some(_) => {
            return Err(tools_fault(format!(
                "tools.{i}.description: must be a string"
            )));
        }
    }
    function.insert("parameters".into(), schema.clone());
    Ok(json!({"type": "function", "function": function}))
}

fn parse_choice(v: Option<&Value>) -> Result<(Option<ToolChoice>, bool), ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok((None, false));
    };
    let choice = match v.get("type").and_then(Value::as_str) {
        Some("auto") => ToolChoice::Auto,
        Some("any") => ToolChoice::Required,
        Some("none") => ToolChoice::None,
        Some("tool") => v
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .map(|n| ToolChoice::Function(n.to_owned()))
            .ok_or_else(|| choice_fault("tool_choice.name: must be a non-empty string".into()))?,
        _ => {
            return Err(choice_fault(
                "tool_choice.type: must be auto, any, tool or none".into(),
            ));
        }
    };
    let single_call = match v.get("disable_parallel_tool_use") {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => {
            return Err(choice_fault(
                "tool_choice.disable_parallel_tool_use: must be true or false".into(),
            ));
        }
    };
    Ok((Some(choice), single_call))
}
