//! OpenAI wire shapes: message content parsing, response bodies and ids.

use super::*;

/// A single chat message.  `content` may be a JSON string or a content-part array.
#[derive(Debug, Deserialize, Serialize)]
pub struct ChatMessageDto {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    /// Assistant's prior reasoning (`reasoning_content`), replayed on the next turn so thinking
    /// models see their own reasoning trace.
    #[serde(default)]
    pub reasoning_content: Option<String>,
    /// Assistant's prior tool calls (OpenAI `[{id,type,function:{name,arguments}}]`), replayed on the
    /// next turn so the model sees its own calls.
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    /// OpenAI's retired spelling of a tool call, which is refused.
    #[serde(default)]
    pub function_call: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/models
// ---------------------------------------------------------------------------

/// The body of `GET /v1/models`.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

/// One hosted model in a [`ModelsResponse`].
#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    /// Unix seconds at which the server started with the model.
    pub created: i64,
    /// The tokens one request may use, prompt and reply together: the longest prompt
    /// [`ChatGenerator::context_length`](crate::ChatGenerator::context_length) reports. Left
    /// off where it is not known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length: Option<usize>,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (non-streaming)
// ---------------------------------------------------------------------------

/// A non-streaming `/v1/chat/completions` reply.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
}

/// The one choice of a [`ChatCompletionResponse`].
#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub message: AssistantMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: String,
    /// The reply stopped at `length` because the context was full; left off otherwise.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub context_full: bool,
}

/// The reply's message.
#[derive(Debug, Serialize)]
pub struct AssistantMessage {
    pub role: &'static str,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OAIToolCall>>,
}

/// OpenAI-shaped tool call (used in both streaming and non-streaming responses).
#[derive(Debug, Clone, Serialize)]
pub struct OAIToolCall {
    pub index: usize,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: OAIFunction,
}

/// The function a tool call names, with its arguments as a JSON string.
#[derive(Debug, Clone, Serialize)]
pub struct OAIFunction {
    pub name: String,
    pub arguments: String,
}

/// OpenAI's `usage` block: the request's token counts.
#[derive(Debug, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptTokensDetails,
    /// Left off a reply without reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

/// What the completion tokens went to.
#[derive(Debug, Serialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u32,
}

/// How much of the prompt was served from a KV prefix cache.
#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u32,
}

impl UsageInfo {
    /// The `usage` block for one finished generation — shared by the non-streaming body and the
    /// streamed `include_usage` chunk, so the two cannot report different numbers.
    pub fn from_outcome(outcome: &ChatOutcome) -> Self {
        Self {
            prompt_tokens: outcome.prompt_tokens,
            completion_tokens: outcome.completion_tokens,
            total_tokens: outcome
                .prompt_tokens
                .saturating_add(outcome.completion_tokens),
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: outcome.cached_tokens,
            },
            completion_tokens_details: (outcome.reasoning_tokens > 0).then_some(
                CompletionTokensDetails {
                    reasoning_tokens: outcome.reasoning_tokens,
                },
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (streaming chunks)
// ---------------------------------------------------------------------------

/// One `chat.completion.chunk` of a streamed reply.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    /// Only on the final `stream_options.include_usage` chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageInfo>,
}

/// The one choice of a [`ChatCompletionChunk`].
#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: DeltaPayload,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: Option<String>,
    /// As [`CompletionChoice::context_full`], on the finishing chunk.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub context_full: bool,
}

/// The `delta` field inside a streaming chunk.  Fields absent when `None`.
#[derive(Debug, Default, Serialize)]
pub struct DeltaPayload {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<OAIToolCall>>,
}

// ---------------------------------------------------------------------------
// Ids and message content
// ---------------------------------------------------------------------------

/// The request field a chat request's prompt comes from, which an over-long prompt's `400` names.
pub const CHAT_INPUT: &str = "messages";

/// Process-monotonic tie-breaker so two requests in the SAME millisecond (routine under
/// `--parallel N`) never mint the same completion `id` — which also keeps the tool-call ids
/// [`tool_call_id`] derives from it distinct.
static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn make_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let seq = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("chatcmpl-{ms}-{seq}")
}

/// Length of a tool-call id, and its alphabet below: the shape Mistral's chat template demands of
/// every replayed `tool_calls[].id` (it `raise_exception`s on anything else), which OpenAI clients
/// treat as an opaque string. One shape for every model keeps a replayed id valid whichever
/// template renders the next turn.
const TOOL_CALL_ID_LEN: usize = 9;
const TOOL_CALL_ID_ALPHABET: &[u8] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// The wire id of the `idx`-th tool call in completion `cid`: a hash of the pair, spelled in
/// [`TOOL_CALL_ID_ALPHABET`]. Deterministic, so the streaming and non-streaming paths agree, and
/// distinct across completions because `cid` is (see [`make_id`]).
pub fn tool_call_id(cid: &str, idx: usize) -> String {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut h = DefaultHasher::new();
    (cid, idx).hash(&mut h);
    let mut n = h.finish();
    let base = TOOL_CALL_ID_ALPHABET.len() as u64;
    (0..TOOL_CALL_ID_LEN)
        .map(|_| {
            let c = TOOL_CALL_ID_ALPHABET[(n % base) as usize] as char;
            n /= base;
            c
        })
        .collect()
}

pub fn unix_ts() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

/// Flatten a DTO `content` field (string OR content-part array) to a plain `String`.
///
/// Anything this server cannot put in the prompt is a [`ParamError`] on `messages` (a `400`), never
/// a silent drop or a JSON rendering: a `content` that is not a string, an array of parts or null,
/// and a part that is not text. Text-only models cannot read an `image_url`, `input_audio` or
/// `file` part, and answering as if the part were absent invents or ignores what it showed.
///
/// `null` (or no `content`) is empty text: an assistant turn that only carries `tool_calls` has
/// it. A `refusal` part (an assistant turn replayed from a refused reply) contributes its refusal
/// text, which is what that turn said; OpenAI defines it for assistant messages only, so any other
/// `role` is refused it like any other non-text part.
///
/// # Errors
///
/// Naming `messages`, for content this server cannot put in the prompt.
pub fn flatten_content(role: &str, v: &Option<serde_json::Value>) -> Result<String, ParamError> {
    let unsupported = |what: String| ParamError {
        param: "messages",
        message: format!("{what} is not supported yet"),
    };
    match v {
        None | Some(serde_json::Value::Null) => Ok(String::new()),
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(serde_json::Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                let kind = part
                    .get("type")
                    .and_then(|t| t.as_str())
                    .ok_or_else(|| unsupported("a content part without a string `type`".into()))?;
                let field = match kind {
                    "text" => "text",
                    "refusal" if role == "assistant" => "refusal",
                    other => return Err(unsupported(format!("a `{other}` content part"))),
                };
                let text = part.get(field).and_then(|t| t.as_str()).ok_or_else(|| {
                    unsupported(format!(
                        "a `{kind}` content part without a string `{field}`"
                    ))
                })?;
                out.push_str(text);
            }
            Ok(out)
        }
        Some(other) => {
            let kind = match other {
                serde_json::Value::Bool(_) => "boolean",
                serde_json::Value::Number(_) => "number",
                _ => "object",
            };
            Err(unsupported(format!(
                "message content of JSON type {kind} (a string or an array of parts)"
            )))
        }
    }
}

pub fn dto_to_engine(dto: &ChatMessageDto) -> Result<ChatMessage, ParamError> {
    Ok(ChatMessage {
        role: dto.role.clone(),
        content: flatten_content(&dto.role, &dto.content)?,
        reasoning_content: dto.reasoning_content.clone(),
        tool_calls: match dto.tool_calls.as_ref() {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => parse_oai_tool_calls(v)?,
        },
        tool_call_id: dto.tool_call_id.clone(),
        name: dto.name.clone(),
    })
}

/// A replayed call's `arguments` string, decoded, and whether it is not JSON and so is kept as
/// it came. An empty string is no arguments.
pub fn decode_arguments(s: &str) -> (serde_json::Value, bool) {
    if s.is_empty() {
        return (serde_json::Value::Object(serde_json::Map::new()), false);
    }
    match serde_json::from_str(s) {
        Ok(decoded) => (decoded, false),
        Err(_) => (serde_json::Value::String(s.to_owned()), true),
    }
}

/// Convert an inbound OpenAI `tool_calls` array (`[{function:{name, arguments}}]`, where `arguments`
/// is a JSON STRING) into engine [`ToolCall`]s with `arguments` parsed to a `Value`. Returns `None`
/// for an empty array and a [`ParamError`] on `messages` when the field is not an array or an entry
/// lacks a non-empty string `function.name` (so a malformed call is refused instead of silently
/// dropped beside the `tool` message that answers it).
fn parse_oai_tool_calls(v: &serde_json::Value) -> Result<Option<Vec<ToolCall>>, ParamError> {
    let bad = |message: String| ParamError {
        param: CHAT_INPUT,
        message,
    };
    let arr = v
        .as_array()
        .ok_or_else(|| bad("message `tool_calls` must be an array".into()))?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut calls = Vec::with_capacity(arr.len());
    for (i, c) in arr.iter().enumerate() {
        let f = c.get("function").ok_or_else(|| {
            bad(format!(
                "tool_calls[{i}] has no non-empty string `function.name`"
            ))
        })?;
        let name = f
            .get("name")
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                bad(format!(
                    "tool_calls[{i}] has no non-empty string `function.name`"
                ))
            })?
            .to_owned();
        let (arguments, arguments_not_json) = match f.get("arguments") {
            Some(serde_json::Value::String(s)) => decode_arguments(s),
            Some(other) => (other.clone(), false),
            None => (serde_json::Value::Object(serde_json::Map::new()), false),
        };
        let id = c.get("id").and_then(|v| v.as_str()).map(str::to_owned);
        calls.push(ToolCall {
            name,
            arguments,
            id,
            arguments_not_json,
        });
    }
    Ok(Some(calls))
}

#[cfg(test)]
#[path = "oai_tests.rs"]
mod tests;
