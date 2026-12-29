//! A Messages request's sampling, budget, reasoning and reply format as [`GenParams`], checked by
//! the same rules as a chat request's.

use infr_chat::{Effort, Thinking};
use serde_json::Value;

use super::{request::MessagesRequest, tools::Tools};
use crate::{
    ChatRequest, GenParams, ParamError, ResponseFormat, ThinkingAsk, request::whole_number,
    unsupported::asks,
};

const EFFORT_FIELD: &str = "output_config.effort";
const THINKING_FIELD: &str = "thinking";

/// The efforts this API names.
const EFFORTS: [Effort; 5] = [
    Effort::Low,
    Effort::Medium,
    Effort::High,
    Effort::Xhigh,
    Effort::Max,
];

fn fault(param: &'static str, message: String) -> ParamError {
    ParamError { param, message }
}

/// `value` as one of this API's efforts.
///
/// # Errors
///
/// The message naming `path`.
pub(super) fn effort_level(value: &Value, path: &str) -> Result<Effort, String> {
    value
        .as_str()
        .and_then(|s| EFFORTS.into_iter().find(|e| e.as_str() == s))
        .ok_or_else(|| {
            let levels = EFFORTS.map(Effort::as_str).join(", ");
            format!("{path}: must be one of {levels}")
        })
}

/// The parameters of `req`, whose tools are `tools` and whose system messages set the effort
/// `message_effort`. `replies` is whether a reply is asked for, with its required `max_tokens`;
/// the token count takes no `max_tokens` and reads none.
///
/// # Errors
///
/// The first field found at fault.
pub(super) fn parse(
    req: &MessagesRequest,
    tools: &Tools,
    message_effort: Option<Effort>,
    replies: bool,
) -> Result<GenParams, ParamError> {
    for (name, value) in [
        ("container", &req.container),
        ("mcp_servers", &req.mcp_servers),
    ] {
        if asks(value.as_ref()) {
            return Err(fault(
                name,
                format!("unsupported parameter: {name} is not supported by this server"),
            ));
        }
    }
    let max_tokens = replies
        .then(
            || match whole_number("max_tokens", req.max_tokens.as_ref())? {
                None => Err(fault("max_tokens", "max_tokens: field required".into())),
                Some(n) if n < 0 => Err(fault(
                    "max_tokens",
                    format!("max_tokens must be >= 0, got {n}"),
                )),
                Some(n) => Ok(u32::try_from(n).unwrap_or(u32::MAX)),
            },
        )
        .transpose()?;
    let stop = match &req.stop_sequences {
        None | Some(Value::Null) => None,
        Some(v @ Value::Array(a)) if a.iter().all(Value::is_string) => Some(v.clone()),
        Some(_) => {
            return Err(fault(
                "stop_sequences",
                "stop_sequences: must be an array of strings".into(),
            ));
        }
    };
    let shared = ChatRequest {
        max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k.clone(),
        stop,
        ..ChatRequest::default()
    };
    let mut params = GenParams::from_request(&shared).map_err(|e| match e.param {
        "stop" => fault("stop_sequences", e.message),
        _ => e,
    })?;
    params.single_tool_call = tools.single_call;
    params.messages_api = true;
    // As Anthropic matches them: a sequence the model writes while it reasons ends nothing.
    params.stop_outside_reasoning = true;
    let output_config = match &req.output_config {
        None | Some(Value::Null) => None,
        Some(v @ Value::Object(_)) => Some(v),
        Some(_) => {
            return Err(fault(
                "output_config",
                "output_config: must be an object".into(),
            ));
        }
    };
    let field = |name: &str| {
        output_config
            .and_then(|c| c.get(name))
            .filter(|v| !v.is_null())
    };
    let request_effort = field("effort")
        .map(|v| effort_level(v, EFFORT_FIELD).map_err(|m| fault("output_config", m)))
        .transpose()?;
    params.thinking = thinking(req.thinking.as_ref(), message_effort.or(request_effort))?;
    // With an effort asked for, a `thinking` that was sent switches reasoning on too.
    params.thinking_beside_effort = req.thinking.as_ref().is_some_and(|t| !t.is_null())
        && params
            .thinking
            .is_some_and(|ask| matches!(ask.thinking, Thinking::On { effort: Some(_) }));
    params.response_format = field("format").map(format).transpose()?;
    params.session = crate::request::session_hint_from_value(
        req.metadata.as_ref().and_then(|m| m.get("user_id")),
    );
    Ok(params)
}

/// What `thinking` and `output_config.effort` ask of the reasoning, `None` where neither says
/// anything. A thinking budget is a target and not a cap, so `budget_tokens` changes nothing.
fn thinking(
    thinking: Option<&Value>,
    effort: Option<Effort>,
) -> Result<Option<ThinkingAsk>, ParamError> {
    let on = |effort: Option<Effort>| ThinkingAsk {
        thinking: Thinking::On { effort },
        field: if effort.is_some() {
            EFFORT_FIELD
        } else {
            THINKING_FIELD
        },
    };
    let Some(thinking) = thinking.filter(|v| !v.is_null()) else {
        return Ok(effort.map(|e| on(Some(e))));
    };
    match thinking.get("type").and_then(Value::as_str) {
        Some("enabled" | "adaptive") => Ok(Some(on(effort))),
        // The effort has no reasoning to scale.
        Some("disabled" | "between_tools") => Ok(Some(ThinkingAsk {
            thinking: Thinking::Off,
            field: THINKING_FIELD,
        })),
        _ => Err(fault(
            THINKING_FIELD,
            "thinking.type: must be enabled, adaptive, disabled or between_tools".into(),
        )),
    }
}

/// `output_config.format`, the chat route's `response_format` with a schema.
fn format(v: &Value) -> Result<ResponseFormat, ParamError> {
    let schema = v.get("schema").filter(|s| s.is_object());
    match (v.get("type").and_then(Value::as_str), schema) {
        (Some("json_schema"), Some(schema)) => Ok(ResponseFormat::JsonSchema(schema.clone())),
        _ => Err(fault(
            "output_config",
            "output_config.format: must be of type json_schema, with a schema object".into(),
        )),
    }
}
