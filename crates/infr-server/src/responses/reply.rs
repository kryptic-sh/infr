//! The OpenAI Responses API reply body (`response` object, `output` items and `usage`).

use serde::Serialize;
use serde_json::Value;

use super::reasoning;
use crate::{
    ChatOutcome, Finish, ReqCtx,
    oai::tool_call_id,
    turn::{Part, Turn},
};

#[derive(Debug, Clone, Serialize)]
pub(super) struct ResponseReply {
    pub id: String,
    pub object: &'static str,
    pub created_at: i64,
    pub status: &'static str,
    pub error: Option<Value>,
    pub incomplete_details: Option<IncompleteDetails>,
    pub model: String,
    pub output: Vec<OutputItem>,
    pub parallel_tool_calls: bool,
    pub store: bool,
    pub usage: Option<ResponseUsage>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct IncompleteDetails {
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum OutputItem {
    Reasoning {
        id: String,
        status: &'static str,
        summary: Vec<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
    Message {
        id: String,
        status: &'static str,
        role: &'static str,
        content: Vec<OutputContent>,
    },
    FunctionCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        arguments: String,
    },
    CustomToolCall {
        id: String,
        status: &'static str,
        call_id: String,
        name: String,
        input: String,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum OutputContent {
    OutputText {
        text: String,
        annotations: Vec<Value>,
    },
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct ResponseUsage {
    pub input_tokens: u32,
    pub input_tokens_details: InputTokensDetails,
    pub output_tokens: u32,
    pub output_tokens_details: OutputTokensDetails,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct InputTokensDetails {
    pub cached_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct OutputTokensDetails {
    pub reasoning_tokens: u32,
}

impl ResponseUsage {
    pub(super) fn from_outcome(outcome: &ChatOutcome) -> Self {
        Self {
            input_tokens: outcome.prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: outcome.cached_tokens,
            },
            output_tokens: outcome.completion_tokens,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: outcome.reasoning_tokens,
            },
            total_tokens: outcome
                .prompt_tokens
                .saturating_add(outcome.completion_tokens),
        }
    }
}

/// Map a [`Finish`] outcome to the Responses API `status` and `incomplete_details`.
pub(super) fn finish_status(finish: Finish) -> (&'static str, Option<IncompleteDetails>) {
    match finish {
        Finish::Length | Finish::ContextFull => (
            "incomplete",
            Some(IncompleteDetails {
                reason: "max_output_tokens",
            }),
        ),
        Finish::Stop | Finish::StopSequence(_) | Finish::ToolCalls => ("completed", None),
    }
}

/// Extract the raw `input` string from a model-emitted JSON `arguments` object for a declared
/// `custom` tool (`{"input": "..."}` or `{"value": "..."}`), falling back to `arguments` itself.
pub(super) fn custom_input_from_arguments(arguments: &str) -> String {
    if let Ok(Value::Object(mut map)) = serde_json::from_str::<Value>(arguments)
        && map.len() == 1
        && let Some(Value::String(s)) = map.remove("input").or_else(|| map.remove("value"))
    {
        return s;
    }
    arguments.to_owned()
}

/// Build a [`ResponseReply`] from a completed or truncated [`Turn`].
pub(super) fn response(
    ctx: ReqCtx,
    turn: Turn,
    parallel_tool_calls: bool,
    custom_tools: &[infr_chat::CustomTool],
) -> ResponseReply {
    let (status, incomplete_details) = finish_status(turn.finish);
    let tail = ctx.cid.strip_prefix("resp_").unwrap_or(&ctx.cid);
    let mut call_idx = 0usize;
    let output = turn
        .parts
        .into_iter()
        .enumerate()
        .map(|(item_idx, part)| match part {
            Part::Reasoning(text) => OutputItem::Reasoning {
                id: format!("rs_{tail}_{item_idx}"),
                status,
                summary: Vec::new(),
                encrypted_content: Some(reasoning::encode(&text)),
            },
            Part::Text(text) => OutputItem::Message {
                id: format!("msg_{tail}_{item_idx}"),
                status,
                role: "assistant",
                content: vec![OutputContent::OutputText {
                    text,
                    annotations: Vec::new(),
                }],
            },
            Part::ToolCall { name, arguments } if custom_tools.iter().any(|t| t.name == name) => {
                let item = OutputItem::CustomToolCall {
                    id: format!("ctc_{tail}_{item_idx}"),
                    status: "completed",
                    call_id: tool_call_id(&ctx.cid, call_idx),
                    name,
                    input: custom_input_from_arguments(&arguments),
                };
                call_idx += 1;
                item
            }
            Part::ToolCall { name, arguments } => {
                let item = OutputItem::FunctionCall {
                    id: format!("fc_{tail}_{item_idx}"),
                    status: "completed",
                    call_id: tool_call_id(&ctx.cid, call_idx),
                    name,
                    arguments,
                };
                call_idx += 1;
                item
            }
            Part::CustomToolCall { name, input } => {
                let item = OutputItem::CustomToolCall {
                    id: format!("ctc_{tail}_{item_idx}"),
                    status: "completed",
                    call_id: tool_call_id(&ctx.cid, call_idx),
                    name,
                    input,
                };
                call_idx += 1;
                item
            }
        })
        .collect();
    ResponseReply {
        id: ctx.cid,
        object: "response",
        created_at: ctx.created,
        status,
        error: None,
        incomplete_details,
        model: ctx.model_id,
        output,
        parallel_tool_calls,
        store: false,
        usage: Some(ResponseUsage::from_outcome(&turn.outcome)),
    }
}
