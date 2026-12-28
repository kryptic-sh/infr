//! `tools` and `tool_choice` as the chat route's: the same `tools` array, choice and one-call
//! rule, so one grammar and one template render serve both APIs. A tool with `defer_loading` is
//! the exception: the prompt does not list it, and it can be called only once a `tool_reference`
//! in the conversation has loaded it.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use crate::{
    ParamError, ToolChoice, request::validate_tool_choice, request::validate_tools,
    unsupported::short_name,
};

pub(super) struct Tools {
    /// An OpenAI `tools` array: every tool the request declares until [`Tools::offer`] leaves
    /// out those that cannot be called.
    pub tools: Option<Value>,
    /// Whether each of them sets `defer_loading`.
    deferred: Vec<bool>,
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
    let mut deferred = Vec::new();
    let tools = match tools {
        None | Some(Value::Null) => None,
        Some(Value::Array(tools)) => {
            let mut functions = Vec::with_capacity(tools.len());
            for (i, tool) in tools.iter().enumerate() {
                functions.push(function_tool(i, tool)?);
                deferred.push(defers(i, tool)?);
            }
            Some(Value::Array(functions))
        }
        Some(_) => return Err(tools_fault("tools: must be an array".into())),
    };
    // As Anthropic has it: the model needs a tool it can call to find the others with.
    if !deferred.is_empty() && deferred.iter().all(|d| *d) {
        return Err(tools_fault(
            "tools: at least one tool must not set defer_loading".into(),
        ));
    }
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
        deferred,
        choice,
        single_call,
    })
}

impl Tools {
    /// Leave in `tools` what the reply may call: the tools the prompt lists, and the deferred
    /// ones among `loaded`. Returns where the latter stand in what is left, as the prompt must
    /// not list them: its start would change, and no cache of it would be of use.
    ///
    /// # Errors
    ///
    /// A `tool_choice` naming a deferred tool that is not loaded: the model has not been told
    /// of it, so a call forced to it would have made-up arguments.
    pub(super) fn offer(&mut self, loaded: &HashSet<String>) -> Result<Vec<usize>, ParamError> {
        let mut unlisted = Vec::new();
        let Some(Value::Array(tools)) = &mut self.tools else {
            return Ok(unlisted);
        };
        let mut callable = Vec::with_capacity(tools.len());
        for (tool, deferred) in std::mem::take(tools).into_iter().zip(&self.deferred) {
            let name = tool["function"]["name"].as_str().unwrap_or_default();
            if *deferred {
                if !loaded.contains(name) {
                    continue;
                }
                unlisted.push(callable.len());
            }
            callable.push(tool);
        }
        *tools = callable;
        // The request declares the forced name, as was checked, so one that is not among these
        // is deferred.
        match &self.choice {
            Some(ToolChoice::Function(forced))
                if !tools
                    .iter()
                    .any(|t| t["function"]["name"] == forced.as_str()) =>
            {
                Err(choice_fault(format!(
                    "tool_choice.name: {:?} is a deferred tool that no tool_reference has loaded",
                    short_name(forced)
                )))
            }
            _ => Ok(unlisted),
        }
    }
}

/// Whether tool `i` is left out of the prompt until a `tool_reference` loads it.
fn defers(i: usize, tool: &Value) -> Result<bool, ParamError> {
    match tool.get("defer_loading") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(deferred)) => Ok(*deferred),
        Some(_) => Err(tools_fault(format!(
            "tools.{i}.defer_loading: must be true or false"
        ))),
    }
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
