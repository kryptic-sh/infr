//! The request body of `POST /v1/responses` and `POST /v1/responses/input_tokens`.
//! Unknown fields (`metadata`, `user`, `service_tier`, `truncation`, `include`, etc.) are
//! ignored, as on `/v1/chat/completions`. `prompt_cache_key` is read as a soft session-affinity
//! hint. Declared fields with a shape of their own are kept as sent and validated by the module
//! that owns them, so a bad one answers `400` naming the field.

use serde::Deserialize;
use serde_json::Value;

use crate::request::null_is_default;
use crate::request::whole_or_absent;

#[derive(Debug, Default, Deserialize)]
pub struct ResponsesRequest {
    /// Absent, `null` or unknown falls back to the default model.
    #[serde(default, deserialize_with = "null_is_default")]
    pub model: String,
    #[serde(default)]
    pub input: Option<Value>,
    #[serde(default)]
    pub instructions: Option<Value>,
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<Value>,
    #[serde(default)]
    pub max_output_tokens: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Not in the OpenAI Responses schema; accepted for parity with `/v1/chat/completions`.
    #[serde(default, deserialize_with = "whole_or_absent")]
    pub top_k: Option<i64>,
    #[serde(default, deserialize_with = "null_is_default")]
    pub stream: bool,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub text: Option<Value>,
    /// Accepted and always answered `false` (this server is stateless).
    #[serde(default)]
    pub store: Option<Value>,
    /// OpenAI `prompt_cache_key`: soft session-affinity hint for multi-slot selection.
    #[serde(default)]
    pub prompt_cache_key: Option<Value>,
    // Declared to be refused by name under the stateless server rule.
    #[serde(default)]
    pub previous_response_id: Option<Value>,
    #[serde(default)]
    pub conversation: Option<Value>,
}
