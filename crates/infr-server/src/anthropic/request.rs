//! The request body of both routes. A field this struct does not declare is ignored, as on the
//! chat route: `metadata`, `service_tier`, `cache_control` and `context_management` among them,
//! which change nothing in the reply. A field with a shape of its own is kept as sent and read by
//! the module that owns it, so a bad one is an error naming it.

use serde::Deserialize;
use serde_json::Value;

use crate::request::{null_is_default, whole_or_absent};

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    /// Absent, `null` or unknown is the default model.
    #[serde(default, deserialize_with = "null_is_default")]
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub system: Option<Value>,
    /// Required by `/v1/messages`, not sent to the token count.
    #[serde(default)]
    pub max_tokens: Option<Value>,
    #[serde(default)]
    pub stop_sequences: Option<Value>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default, deserialize_with = "whole_or_absent")]
    pub top_k: Option<i64>,
    #[serde(default, deserialize_with = "null_is_default")]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<Value>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub output_config: Option<Value>,
    /// Anthropic `metadata` (`user_id` is read as a soft session-affinity hint).
    #[serde(default)]
    pub metadata: Option<Value>,
    // Declared only to be refused.
    #[serde(default)]
    pub container: Option<Value>,
    #[serde(default)]
    pub mcp_servers: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Value,
    /// A system message's own: how long it stays in the prompt.
    #[serde(default)]
    pub clear_at: Option<Value>,
    /// A system message's own: an effort from there on.
    #[serde(default)]
    pub output_config: Option<Value>,
}
