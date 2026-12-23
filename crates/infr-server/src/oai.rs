//! OpenAI wire shapes: message content parsing, response bodies, error envelopes and ids.

use super::*;

/// A single chat message.  `content` may be a JSON string or a content-part array.
#[derive(Debug, Deserialize, Serialize)]
pub struct ChatMessageDto {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    /// Assistant's prior tool calls (OpenAI `[{id,type,function:{name,arguments}}]`), replayed on the
    /// next turn so the model sees its own calls.
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/models
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (non-streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: UsageInfo,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub message: AssistantMessage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: String,
}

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

#[derive(Debug, Clone, Serialize)]
pub struct OAIFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    pub prompt_tokens_details: PromptTokensDetails,
}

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
        }
    }
}

// ---------------------------------------------------------------------------
// Response DTOs — /v1/chat/completions  (streaming chunks)
// ---------------------------------------------------------------------------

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

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: DeltaPayload,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<ChatLogprobs>,
    pub finish_reason: Option<String>,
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
// Error envelopes, ids and message content
// ---------------------------------------------------------------------------

/// The request field a chat request's prompt comes from, which an over-long prompt's `400` names.
pub(super) const CHAT_INPUT: &str = "messages";

/// The OpenAI error envelope — `{"error": {"message": .., "type": ..}}` — that every failure this
/// server reports is wrapped in, whether it leaves as an HTTP body or as an SSE frame.
///
/// This is a WIRE format: clients (the OpenAI SDKs, `curl | jq .error.message`) match on the outer
/// key and on `type`, and two tests pin the shape. It was spelled out inline at three call sites,
/// two of which were character-for-character identical; the third ([`param_error`]) adds `param` and
/// `code` on top rather than being a different envelope. Building the common two fields here means
/// a renamed key cannot reach only some of the responses.
pub(super) fn error_body(msg: &str, ty: &str) -> serde_json::Value {
    serde_json::json!({"error": {"message": msg, "type": ty}})
}

/// A terminal SSE error frame: `data: {"error":{...}}`. Distinguishable from a normal
/// `chat.completion.chunk` and from `[DONE]`, so a client can tell a mid-stream failure apart from a
/// clean completion (audit finding 1).
pub(super) fn sse_error_event(body: &serde_json::Value) -> Event {
    Event::default().data(body.to_string())
}

pub(super) fn json_error(status: StatusCode, msg: String) -> Response {
    (status, Json(error_body(&msg, "server_error"))).into_response()
}

/// An `invalid_request_error` — the request is at fault and resending it unchanged will not help.
/// `param` names the offending field and `code` is OpenAI's machine-readable reason, where there
/// is one (`null` otherwise).
///
/// Two fields on top of the shared [`error_body`], and they are deliberately absent from the
/// server-error responses rather than emitted as nulls there: `param` only means something when a
/// specific request field is at fault, and OpenAI's own 5xx bodies carry neither. `code` is
/// present even when null because SDKs read `error.code` on a 4xx. Appending them keeps the key
/// order (`message`, `type`, `param`, `code`) the responses have always had; `serde_json`'s
/// `preserve_order` makes that order observable on the wire.
pub(super) fn invalid_request(
    status: StatusCode,
    param: Option<&str>,
    code: Option<&str>,
    msg: String,
) -> Response {
    (status, Json(invalid_request_body(param, code, &msg))).into_response()
}

/// The body of [`invalid_request`], for the SSE error frame as well as the HTTP response.
fn invalid_request_body(param: Option<&str>, code: Option<&str>, msg: &str) -> serde_json::Value {
    let mut body = error_body(msg, "invalid_request_error");
    body["error"]["param"] = serde_json::json!(param);
    body["error"]["code"] = serde_json::json!(code);
    body
}

/// The over-long-prompt error, identical on both paths: a `400` body, or a streamed error frame.
/// `input` is the request field the prompt came from — `messages`, or a raw completion's `prompt`.
fn context_length_body(c: &ContextLengthExceeded, input: &str) -> serde_json::Value {
    invalid_request_body(Some(input), Some("context_length_exceeded"), &c.message)
}

/// The `400` body for a generator error that is the request's fault — an over-long prompt, or a
/// [`ParamError`] the generator could not honour — or `None` for a failure of the server's own.
/// `input` is as for [`context_length_body`].
pub(super) fn request_error_body(e: &anyhow::Error, input: &str) -> Option<serde_json::Value> {
    if let Some(c) = e.downcast_ref::<ContextLengthExceeded>() {
        return Some(context_length_body(c, input));
    }
    e.downcast_ref::<ParamError>()
        .map(|p| invalid_request_body(Some(p.param), None, &p.message))
}

/// A generator error as an HTTP response: its typed body with a `400`, else a `500`.
pub(super) fn error_response(e: &anyhow::Error, input: &str) -> Response {
    match request_error_body(e, input) {
        Some(body) => (StatusCode::BAD_REQUEST, Json(body)).into_response(),
        None => json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

/// A body the JSON extractor refused. Malformed JSON and wrong field types are a `400` (not axum's
/// default `422`, which no OpenAI client expects); a body over the size limit keeps its `413` and a
/// missing JSON content type its `415`, because those say something a client can fix differently.
pub(super) fn body_rejection(e: JsonRejection) -> Response {
    let status = match e.status() {
        s @ (StatusCode::PAYLOAD_TOO_LARGE | StatusCode::UNSUPPORTED_MEDIA_TYPE) => s,
        _ => StatusCode::BAD_REQUEST,
    };
    invalid_request(status, None, None, e.body_text())
}

/// OpenAI-shaped 400 for a bad request parameter (`invalid_request_error`, with the offending
/// `param` named). NOT a clamp and NOT a panic — see [`GenParams::from_request`].
pub(super) fn param_error(param: Option<&str>, msg: String) -> Response {
    invalid_request(StatusCode::BAD_REQUEST, param, None, msg)
}

/// Process-monotonic tie-breaker so two requests in the SAME millisecond (routine under
/// `--parallel N`) never mint the same completion `id` — which also keeps the tool-call ids
/// [`tool_call_id`] derives from it distinct (audit finding 4).
static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(super) fn make_id() -> String {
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
pub(super) fn tool_call_id(cid: &str, idx: usize) -> String {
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

pub(super) fn unix_ts() -> i64 {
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

pub(super) fn dto_to_engine(dto: &ChatMessageDto) -> Result<ChatMessage, ParamError> {
    Ok(ChatMessage {
        role: dto.role.clone(),
        content: flatten_content(&dto.role, &dto.content)?,
        tool_calls: match dto.tool_calls.as_ref() {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => parse_oai_tool_calls(v)?,
        },
        tool_call_id: dto.tool_call_id.clone(),
        name: dto.name.clone(),
    })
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
        let arguments = match f.get("arguments") {
            Some(serde_json::Value::String(s)) => {
                serde_json::from_str(s).unwrap_or(serde_json::Value::String(s.clone()))
            }
            Some(other) => other.clone(),
            None => serde_json::Value::Object(serde_json::Map::new()),
        };
        let id = c.get("id").and_then(|v| v.as_str()).map(str::to_owned);
        calls.push(ToolCall {
            name,
            arguments,
            id,
        });
    }
    Ok(Some(calls))
}

#[cfg(test)]
#[path = "oai_tests.rs"]
mod tests;
