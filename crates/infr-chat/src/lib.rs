//! Shared chat text logic — turning conversations into model prompts and parsing model output back
//! out. **No GPU, no model, no inference.** Used by `infr-llama` (to feed the forward pass), by
//! `infr-server` (the OpenAI-shaped API) and by `infr-cli` (`infr run`'s streaming), so prompt
//! rendering lives in ONE place instead of being re-implemented next to each backend.
//!
//! - [`render_chat_jinja`] / [`render_chat_user`] — render a GGUF's embedded `tokenizer.chat_template`
//!   (jinja, via minijinja) into a prompt string. A missing template and one that fails to render
//!   are a [`TemplateError`]; callers fail loud rather than fabricate a default — infr only
//!   supports models that ship a chat template. A program calls
//!   [`worker::init`] first in `main`, so that they render in a process of their own.
//! - [`ChatStream`] / [`parse_any_tool_calls`] — split model output into reasoning, content, and
//!   tool calls across every supported dialect (Hermes JSON, XML parameters, Gemma pipe-marker,
//!   and Llama-3 bare JSON).

mod format;
mod generation;
mod harmony;
mod logprob;
mod markers;
mod mistral;
mod probe;
mod pyformat;
mod pynum;
mod pystr;
mod pyvalue;
mod reasoning;
mod stream;
mod system_turns;
mod template;
mod thinking;
mod tojson;
mod tool_schemas;
mod tools;
pub mod worker;

pub use format::OutputFormat;
pub use logprob::{TokenLogprob, TokenLogprobAlt};
pub use markers::{Marker, MarkerIds, strip_markers};
pub use reasoning::{split_channels, split_reasoning, split_think};
pub use stream::{ChatStream, Delta, REASONING_WS_MAX_BYTES, prompt_prefills_think};
pub use system_turns::{
    UserTurnAfterToolNote, fold_system_messages, fold_system_messages_in_tool_exchanges,
    is_system_role, renders_tool_result, renders_tool_result_across_system, takes_later_system,
};
#[doc(hidden)]
pub use template::render_probe;
pub use template::{
    CHAT_TEMPLATE_BYTES_MAX, RenderError, TemplateError, TemplateFileError, load_template_file,
    render_chat_jinja, render_chat_jinja_at, render_chat_jinja_with, render_chat_jinja_with_at,
    render_chat_oai, render_chat_oai_thinking, render_chat_oai_thinking_with, render_chat_user,
    render_chat_user_at, render_chat_user_with, render_chat_user_with_at, render_template,
    render_template_at, thinking_enabled,
};
pub use thinking::{
    Effort, REASONING_OPENERS, TEMPLATE_MESSAGE_CAPACITY, Thinking, ThinkingSupport, ThinkingVars,
    bounded_message, may_reason, thinking_support,
};
pub use tool_schemas::{ParamTypes, ToolSchemas};
pub use tools::{
    CustomTool, CustomToolFormat, GrammarSyntax, ToolCall, ToolChoice, parse_any_tool_calls,
    parse_hermes_tool_calls, parse_tool_calls,
};

/// One chat message (OpenAI-shaped; tool fields preserved for the agentic round-trip).
#[derive(Clone, Debug, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// The assistant's prior reasoning (OpenAI `message.reasoning_content`), replayed into the
    /// prompt on later turns so thinking models see their own reasoning trace.
    pub reasoning_content: Option<String>,
    /// The assistant's OUTGOING tool calls (OpenAI `message.tool_calls`), replayed into the prompt on
    /// the next turn so the model sees its own prior calls. Empty/None for non-assistant messages.
    pub tool_calls: Option<Vec<ToolCall>>,
    /// For a `tool`-role result message: which call it answers (OpenAI `tool_call_id`).
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}
