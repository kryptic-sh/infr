//! Responses API parameters (`previous_response_id`, `conversation`, `stream`, `store`,
//! `max_output_tokens`, `temperature`, `top_p`, `top_k`, `parallel_tool_calls`, `reasoning`,
//! `text.format`) validated into [`GenParams`].

use infr_chat::{Effort, Thinking};
use serde_json::Value;

use super::request::ResponsesRequest;
use crate::{
    ChatRequest, GenParams, ParamError, ResponseFormat, ThinkingAsk, request::whole_number,
    unsupported::asks,
};

const EFFORT_FIELD: &str = "reasoning.effort";

fn fault(param: &'static str, message: String) -> ParamError {
    ParamError { param, message }
}

/// Validate `req` into [`GenParams`]. When `replies` is `true`, streaming is refused (not
/// implemented yet) and `max_output_tokens` is read.
///
/// # Errors
///
/// Names the parameter at fault (`previous_response_id`, `conversation`, `stream`, `store`,
/// `max_output_tokens`, `temperature`, `top_p`, `top_k`, `parallel_tool_calls`, `reasoning`,
/// `reasoning.effort`, `text`, `text.format`).
pub(super) fn parse(req: &ResponsesRequest, replies: bool) -> Result<GenParams, ParamError> {
    for (name, value) in [
        ("previous_response_id", &req.previous_response_id),
        ("conversation", &req.conversation),
    ] {
        if asks(value.as_ref()) {
            return Err(fault(
                name,
                format!("unsupported parameter: {name} is not supported by this server"),
            ));
        }
    }
    if replies && req.stream {
        return Err(fault(
            "stream",
            "unsupported parameter: stream is not supported by this server yet".into(),
        ));
    }
    match req.store.as_ref() {
        None | Some(Value::Null | Value::Bool(_)) => {}
        Some(_) => return Err(fault("store", "store must be true or false".into())),
    }
    let max_tokens = replies
        .then(
            || match whole_number("max_output_tokens", req.max_output_tokens.as_ref())? {
                None => Ok(None),
                Some(n) if n < 0 => Err(fault(
                    "max_output_tokens",
                    format!("max_output_tokens must be >= 0, got {n}"),
                )),
                Some(n) => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
            },
        )
        .transpose()?
        .flatten();
    let shared = ChatRequest {
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        parallel_tool_calls: req.parallel_tool_calls.clone(),
        ..ChatRequest::default()
    };
    let mut params = GenParams::from_request(&shared)?;
    params.thinking = parse_reasoning(req.reasoning.as_ref())?;
    params.response_format = parse_text(req.text.as_ref())?;
    Ok(params)
}

fn parse_reasoning(v: Option<&Value>) -> Result<Option<ThinkingAsk>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(obj) = v.as_object() else {
        return Err(fault("reasoning", "reasoning must be an object".into()));
    };
    let Some(effort) = obj.get("effort").filter(|e| !e.is_null()) else {
        return Ok(None);
    };
    if effort.as_str() == Some("none") {
        return Ok(Some(ThinkingAsk {
            thinking: Thinking::Off,
            field: EFFORT_FIELD,
        }));
    }
    let level = effort
        .as_str()
        .and_then(|s| Effort::ALL.into_iter().find(|e| e.as_str() == s))
        .ok_or_else(|| {
            let levels = Effort::ALL.map(Effort::as_str).join(", ");
            fault(
                EFFORT_FIELD,
                format!("{EFFORT_FIELD} must be null or one of none, {levels}"),
            )
        })?;
    Ok(Some(ThinkingAsk {
        thinking: Thinking::On {
            effort: Some(level),
        },
        field: EFFORT_FIELD,
    }))
}

fn parse_text(v: Option<&Value>) -> Result<Option<ResponseFormat>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(obj) = v.as_object() else {
        return Err(fault("text", "text must be an object".into()));
    };
    let Some(fmt) = obj.get("format").filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    let Some(fmt_obj) = fmt.as_object() else {
        return Err(fault("text.format", "text.format must be an object".into()));
    };
    let kind = fmt_obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        fault(
            "text.format",
            "text.format must be an object with a string `type`".into(),
        )
    })?;
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseFormat::JsonObject)),
        "json_schema" => {
            let schema = match fmt_obj.get("schema") {
                Some(s) if s.is_object() => s.clone(),
                _ => {
                    return Err(fault(
                        "text.format",
                        "text.format.schema must be a JSON schema object".into(),
                    ));
                }
            };
            Ok(Some(ResponseFormat::JsonSchema(schema)))
        }
        other => Err(fault(
            "text.format",
            format!(
                "text.format.type must be \"text\", \"json_object\" or \"json_schema\", \
                 got {other:?}"
            ),
        )),
    }
}
