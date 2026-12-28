//! `tools` and `tool_choice` for the Responses API, mapped into the OpenAI chat shape so one
//! grammar and template path serves both APIs, with `custom` tool format metadata preserved for
//! grammar validation/enforcement and `custom_tool_call` output items. Hosted tools
//! (`web_search`, etc.) are dropped with a warning unless `tool_choice` forces one.

use std::collections::HashSet;

use infr_chat::{CustomTool, CustomToolFormat, GrammarSyntax};
use serde_json::{Map, Value, json};

use crate::{
    ParamError, ToolChoice,
    request::{validate_tool_choice, validate_tools},
    unsupported::short_name,
};

pub(super) struct Tools {
    pub tools: Option<Value>,
    pub choice: Option<ToolChoice>,
    pub custom_tools: Vec<CustomTool>,
    pub dropped_hosted: Vec<String>,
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

/// Parse Responses `tools` and `tool_choice`.
///
/// Function tools (`{"type": "function", "name": ..., "parameters": ...}`) and custom tools
/// (`{"type": "custom", "name": ..., "format": ...}`) convert to the OpenAI chat shape for
/// template rendering, while `custom` tool formats are retained in [`Tools::custom_tools`].
/// Hosted tools (`web_search`, `file_search`, etc.) are dropped and recorded in
/// [`Tools::dropped_hosted`] so the caller can log a warning.
///
/// # Errors
///
/// A malformed tool definition, an unsupported `tool_choice` (including forcing a hosted tool),
/// a `custom` tool with an unsupported grammar syntax/format, or a forced tool not present in
/// `tools` with the matching kind.
pub(super) fn parse(
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
) -> Result<Tools, ParamError> {
    let mut dropped_hosted = Vec::new();
    let mut custom_tools = Vec::new();
    let mut function_names = HashSet::new();
    let mut all_names = HashSet::new();
    let tools = match tools {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            let mut declared = Vec::new();
            for (i, item) in items.iter().enumerate() {
                let Some(kind) = item.get("type").and_then(Value::as_str) else {
                    return Err(tools_fault(format!("tools[{i}].type: must be a string")));
                };
                match kind {
                    "function" => {
                        let tool = function_tool(i, item)?;
                        let name = tool["function"]["name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_owned();
                        if custom_tools.iter().any(|t: &CustomTool| t.name == name) {
                            return Err(tools_fault(format!(
                                "tools[{i}].name: duplicate tool name {name:?}"
                            )));
                        }
                        all_names.insert(name.clone());
                        function_names.insert(name);
                        declared.push(tool);
                    }
                    "custom" => {
                        let (tool, custom) = custom_tool(i, item)?;
                        if !all_names.insert(custom.name.clone()) {
                            return Err(tools_fault(format!(
                                "tools[{i}].name: duplicate tool name {:?}",
                                custom.name
                            )));
                        }
                        custom_tools.push(custom);
                        declared.push(tool);
                    }
                    _ => dropped_hosted.push(short_name(kind)),
                }
            }
            (!declared.is_empty()).then_some(Value::Array(declared))
        }
        Some(_) => return Err(tools_fault("tools: must be an array".into())),
    };
    validate_tools(tools.as_ref())?;
    let choice = parse_choice(tool_choice)?;
    validate_tool_choice(choice.as_ref(), tools.as_ref())?;
    match &choice {
        Some(ToolChoice::Function(name)) if !function_names.contains(name) => {
            return Err(choice_fault(format!(
                "tool_choice {name:?} names no function tool in `tools`"
            )));
        }
        Some(ToolChoice::Custom(name)) if !custom_tools.iter().any(|t| t.name == *name) => {
            return Err(choice_fault(format!(
                "tool_choice {name:?} names no custom tool in `tools`"
            )));
        }
        _ => {}
    }
    Ok(Tools {
        tools,
        choice,
        custom_tools,
        dropped_hosted,
    })
}

fn read_name_and_description(
    i: usize,
    tool: &Value,
) -> Result<(String, Option<String>), ParamError> {
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| tools_fault(format!("tools[{i}].name: must be a non-empty string")))?
        .to_owned();
    let description = match tool.get("description") {
        None | Some(Value::Null) => None,
        Some(Value::String(d)) => Some(d.clone()),
        Some(_) => {
            return Err(tools_fault(format!(
                "tools[{i}].description: must be a string"
            )));
        }
    };
    Ok((name, description))
}

fn function_tool(i: usize, tool: &Value) -> Result<Value, ParamError> {
    let (name, description) = read_name_and_description(i, tool)?;
    let mut function = Map::new();
    function.insert("name".into(), name.into());
    if let Some(d) = description {
        function.insert("description".into(), d.into());
    }
    match tool.get("parameters") {
        None | Some(Value::Null) => {}
        Some(p) if p.is_object() => {
            function.insert("parameters".into(), p.clone());
        }
        Some(_) => {
            return Err(tools_fault(format!(
                "tools[{i}].parameters: must be an object"
            )));
        }
    }
    Ok(json!({"type": "function", "function": function}))
}

fn custom_tool(i: usize, tool: &Value) -> Result<(Value, CustomTool), ParamError> {
    let (name, description) = read_name_and_description(i, tool)?;
    let format = parse_custom_format(i, tool.get("format"))?;
    let mut function = Map::new();
    function.insert("name".into(), name.clone().into());
    if let Some(d) = description {
        function.insert("description".into(), d.into());
    }
    function.insert(
        "parameters".into(),
        json!({
            "type": "object",
            "properties": { "input": { "type": "string" } },
            "required": ["input"],
            "additionalProperties": false,
        }),
    );
    Ok((
        json!({"type": "function", "function": function}),
        CustomTool { name, format },
    ))
}

fn parse_custom_format(i: usize, format: Option<&Value>) -> Result<CustomToolFormat, ParamError> {
    let Some(format) = format.filter(|v| !v.is_null()) else {
        return Ok(CustomToolFormat::Text);
    };
    let Some(obj) = format.as_object() else {
        return Err(tools_fault(format!("tools[{i}].format: must be an object")));
    };
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| tools_fault(format!("tools[{i}].format.type: must be a string")))?;
    match kind {
        "text" => Ok(CustomToolFormat::Text),
        "grammar" => {
            let syntax = match obj.get("syntax").and_then(Value::as_str) {
                Some("lark") => GrammarSyntax::Lark,
                Some("regex") => GrammarSyntax::Regex,
                _ => {
                    return Err(tools_fault(format!(
                        "tools[{i}].format.syntax: must be \"lark\" or \"regex\""
                    )));
                }
            };
            let definition = obj
                .get("definition")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    tools_fault(format!(
                        "tools[{i}].format.definition: must be a non-empty string"
                    ))
                })?
                .to_owned();
            Ok(CustomToolFormat::Grammar { syntax, definition })
        }
        other => Err(tools_fault(format!(
            "tools[{i}].format.type: must be \"text\" or \"grammar\", got {other:?}"
        ))),
    }
}

fn parse_choice(v: Option<&Value>) -> Result<Option<ToolChoice>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match v {
        Value::String(s) => match s.as_str() {
            "auto" => Ok(Some(ToolChoice::Auto)),
            "none" => Ok(Some(ToolChoice::None)),
            "required" => Ok(Some(ToolChoice::Required)),
            other => Err(choice_fault(format!(
                "tool_choice must be \"auto\", \"required\", \"none\", or a function object, \
                 got {other:?}"
            ))),
        },
        Value::Object(obj) => match obj.get("type").and_then(Value::as_str) {
            Some("function") => obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .map(|n| Some(ToolChoice::Function(n.to_owned())))
                .ok_or_else(|| choice_fault("tool_choice.name: must be a non-empty string".into())),
            Some("custom") => obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|n| !n.is_empty())
                .map(|n| Some(ToolChoice::Custom(n.to_owned())))
                .ok_or_else(|| choice_fault("tool_choice.name: must be a non-empty string".into())),
            Some(kind) => Err(choice_fault(format!(
                "unsupported parameter: tool_choice forcing `{}` is not supported by this server",
                short_name(kind)
            ))),
            None => Err(choice_fault(
                "tool_choice object must have a string `type`".into(),
            )),
        },
        _ => Err(choice_fault(
            "tool_choice must be \"auto\", \"required\", \"none\", or a function object".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosted_tools_are_dropped_unless_tool_choice_forces_one() {
        let tools = json!([
            {"type": "web_search"},
            {"type": "function", "name": "weather", "parameters": {"type": "object"}}
        ]);
        let parsed = parse(Some(&tools), None).unwrap();
        assert_eq!(parsed.dropped_hosted, ["web_search"]);
        assert_eq!(
            parsed.tools,
            Some(json!([{
                "type": "function",
                "function": {"name": "weather", "parameters": {"type": "object"}}
            }]))
        );

        let forced = json!({"type": "web_search"});
        let Err(err) = parse(Some(&tools), Some(&forced)) else {
            panic!("forcing hosted tool must fail");
        };
        assert_eq!(err.param, "tool_choice");
        assert!(err.message.contains("web_search"), "{}", err.message);
    }

    #[test]
    fn only_hosted_tools_with_required_choice_is_refused() {
        let tools = json!([{"type": "web_search"}]);
        let parsed = parse(Some(&tools), Some(&json!("auto"))).unwrap();
        assert_eq!(parsed.tools, None);
        assert_eq!(parsed.dropped_hosted, ["web_search"]);

        let Err(err) = parse(Some(&tools), Some(&json!("required"))) else {
            panic!("required with no callable tools must fail");
        };
        assert_eq!(err.param, "tool_choice");
    }
}
