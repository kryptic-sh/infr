//! The chat request body, `ChatRequest` and `StreamOptions`, and the re-exports of what reads
//! and validates its fields.

use super::*;

mod lenient;
mod logit_bias;
mod params;
mod response_format;
mod thinking;
mod tools;

pub use lenient::{minus_one_is_unset, null_is_default, whole_number};
pub use logit_bias::LogitBiasArg;
#[cfg(test)]
use params::STOP_SEQUENCE_MAX_BYTES;
pub use params::{
    GenParams, MAX_TOP_LOGPROBS, check_against_model, session_hint_from_value, session_key_hash,
};
pub use response_format::ResponseFormat;
pub use thinking::ThinkingAsk;
pub use tools::{parse_tool_choice, validate_tool_choice, validate_tools};

pub use crate::error::ParamError;

// ---------------------------------------------------------------------------
// Request DTOs
// ---------------------------------------------------------------------------

/// Top-level chat completion request (OpenAI wire format).
///
/// A field this struct does not declare is IGNORED (no `deny_unknown_fields`), so that an OpenAI
/// client sending `user` or `store` is not refused; llama.cpp's `grammar` is one. A declared
/// field with an invalid value is a `400` ([`GenParams::from_request`]), and so is `n` above 1
/// or a field asking for something the server does not do, such as `functions`.
#[derive(Debug, Default, Deserialize)]
pub struct ChatRequest {
    /// Absent, `null` or unknown is the default model.
    #[serde(default, deserialize_with = "null_is_default")]
    pub model: String,
    pub messages: Vec<ChatMessageDto>,
    #[serde(default, deserialize_with = "null_is_default")]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    /// OpenAI `tool_choice`: `"auto"` | `"required"` | `"none"` | `{"type":"function","function":
    /// {"name":..}}`. Parsed into [`ToolChoice`] by `parse_tool_choice`.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// OpenAI `parallel_tool_calls`: `false` allows one tool call a reply. A raw value, as `n`.
    #[serde(default)]
    pub parallel_tool_calls: Option<serde_json::Value>,
    /// OpenAI `reasoning_effort`: `"none"` switches reasoning off, a level asks for it. A raw
    /// value, as `n`.
    #[serde(default)]
    pub reasoning_effort: Option<serde_json::Value>,
    /// llama.cpp/vLLM extension; only `enable_thinking` is taken. A raw value, as `n`.
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
    /// `-1` means "not set": the server's default reply budget (`sampling.max_new`), NOT
    /// llama.cpp's `n_predict: -1` "until the context is full" — an unbounded reply is what the
    /// default budget exists to prevent.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_tokens: Option<u32>,
    /// OpenAI's rename of `max_tokens`. Preferred when both are present.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Not in the OpenAI schema; llama.cpp/vLLM/Ollama all accept it and so do we. A raw value,
    /// as `n`, `top_logprobs`, and `repeat_last_n`, so a non-integer or out-of-range value is a
    /// `400` naming `top_k`.
    #[serde(default)]
    pub top_k: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub seed: Option<u64>,
    /// `"\n"` or `["\n", "END"]`, at most `MAX_STOP_SEQUENCES`.
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// llama.cpp extension (1.0 = off): prompt-seeded over the last `repeat_last_n` tokens.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// llama.cpp extension: how many recent tokens (prompt-seeded) `repeat_penalty` looks back
    /// over (`0` disables `repeat_penalty`; the default is the generator's). A raw value, as `n`
    /// and `top_logprobs`, so a non-integer or out-of-range value is a `400` naming
    /// `repeat_last_n`.
    #[serde(default)]
    pub repeat_last_n: Option<serde_json::Value>,
    /// llama.cpp/vLLM extension (0 = off): drop tokens less likely than `min_p` times the top one.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// OpenAI `logit_bias`: `{"<token id>": bias}`. Kept as the client sent it so a malformed
    /// map is a `400` naming the parameter, not a body-parse failure.
    #[serde(default)]
    pub logit_bias: Option<LogitBiasArg>,
    /// OpenAI `n`: how many choices to return. Only one is supported. A raw value for the same
    /// reason as `logit_bias`; see [`GenParams::from_request`].
    #[serde(default)]
    pub n: Option<serde_json::Value>,
    /// OpenAI `logprobs`: include each generated token's log probability.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// OpenAI `top_logprobs`: how many most likely alternatives to include per token, up to
    /// `MAX_TOP_LOGPROBS`, which is also what an absent one means with `logprobs: true`. A raw
    /// value, as `n`.
    #[serde(default)]
    pub top_logprobs: Option<serde_json::Value>,
    /// OpenAI `stream_options`; only `include_usage` is read.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// OpenAI `response_format`, as sent; validated into [`GenParams::response_format`], so a
    /// malformed one is a `400` naming the field rather than a body rejection.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    /// OpenAI `prompt_cache_key`: soft session-affinity hint for multi-slot selection.
    #[serde(default)]
    pub prompt_cache_key: Option<serde_json::Value>,
    // The rest are declared only to be refused (see the `unsupported` module).
    #[serde(default)]
    pub functions: Option<serde_json::Value>,
    #[serde(default)]
    pub function_call: Option<serde_json::Value>,
    #[serde(default)]
    pub modalities: Option<serde_json::Value>,
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    #[serde(default)]
    pub web_search_options: Option<serde_json::Value>,
    #[serde(default)]
    pub moderation: Option<serde_json::Value>,
}

/// OpenAI `stream_options`. With `include_usage`, a streamed reply ends with one extra chunk that
/// carries `usage` and an empty `choices` array, just before `[DONE]`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default, deserialize_with = "null_is_default")]
    pub include_usage: bool,
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
