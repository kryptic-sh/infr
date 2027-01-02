//! `system` and `messages` as the history the chat template renders: content blocks become a
//! message's text, its reasoning, its tool calls and the `tool` messages that answer them.

mod documents;
mod references;

use std::collections::HashSet;

use infr_chat::{ChatMessage, Effort, ToolCall};
use serde_json::Value;

use self::references::{Catalog, References};
use super::{params::effort_level, request::Message, tools::Tools};
use crate::{ParamError, unsupported::short_name};

/// What the model reads in place of an image, which it cannot see. An error would block every
/// later turn, as a client resends the whole conversation.
pub(super) const IMAGE_NOTE: &str = "[An image was here, which this model cannot see.]";

/// Put before the result of a tool call that failed (`is_error`), which a chat template has no
/// place for.
const ERROR_PREFIX: &str = "Error: ";

/// Between a tool result and the text sent beside it.
const BESIDE_SEPARATOR: &str = "\n\n";

/// How the `system` block starts in which Claude Code names itself for billing.
const ATTRIBUTION_PREFIX: &str = "x-anthropic-billing-header:";

/// Who wrote a turn, which decides the blocks it may hold.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    User,
    Assistant,
}

/// One content block that says something to the model.
enum Block {
    Text(String),
    Thinking(String),
    ToolUse(ToolCall),
    ToolResult { id: String, content: String },
}

fn fault(message: String) -> ParamError {
    ParamError {
        param: "messages",
        message,
    }
}

/// What `system` and `messages` give a request.
pub(super) struct History {
    pub messages: Vec<ChatMessage>,
    /// The effort a system message set for the reply, over the request's own.
    pub effort: Option<Effort>,
    /// The tools a `tool_reference` loaded.
    pub loaded: HashSet<String>,
}

/// The `output_config.effort` of the system messages, followed to the one in force: a level
/// starts at a user turn with new input, which one holding only tool results is not, and holds
/// until another starts.
#[derive(Default)]
struct Efforts {
    /// The user turn that is open holds new input.
    new_input: bool,
    /// Set where no such turn stood before it, so waiting for the next.
    waiting: Option<Effort>,
    in_force: Option<Effort>,
}

impl Efforts {
    fn system(&mut self, level: Effort) {
        if self.new_input {
            self.in_force = Some(level);
            self.waiting = None;
        } else {
            self.waiting = Some(level);
        }
    }

    fn user(&mut self, content: &Value) {
        let new_input = content.as_array().is_none_or(|blocks| {
            blocks
                .iter()
                .any(|b| b.get("type").and_then(Value::as_str) != Some("tool_result"))
        });
        if new_input {
            self.new_input = true;
            self.in_force = self.waiting.take().or(self.in_force);
        }
    }

    fn assistant(&mut self) {
        self.new_input = false;
    }
}

/// One system message inside `messages`.
struct SystemTurn {
    text: String,
    /// `clear_at: "next_user_message"`: in the prompt only while no user message follows it.
    turn_scoped: bool,
    effort: Option<Effort>,
}

fn system_turn(i: usize, message: &Message) -> Result<SystemTurn, ParamError> {
    let path = format!("messages.{i}");
    let text = text_only(&message.content, &format!("{path}.content")).map_err(fault)?;
    let turn_scoped = match &message.clear_at {
        None | Some(Value::Null) => false,
        Some(Value::String(at)) if at == "never" => false,
        Some(Value::String(at)) if at == "next_user_message" => true,
        Some(_) => {
            return Err(fault(format!(
                "{path}.clear_at: must be next_user_message or never"
            )));
        }
    };
    let effort = match &message.output_config {
        None | Some(Value::Null) => None,
        Some(_) if turn_scoped => {
            return Err(fault(format!(
                "{path}.output_config: not permitted on a turn-scoped system message"
            )));
        }
        Some(Value::Object(config)) => {
            let other = config
                .iter()
                .find(|(key, value)| *key != "effort" && !value.is_null());
            if let Some((key, _)) = other {
                return Err(fault(format!(
                    "{path}.output_config.{}: a system message sets the effort only",
                    short_name(key)
                )));
            }
            config
                .get("effort")
                .filter(|v| !v.is_null())
                .map(|v| effort_level(v, &format!("{path}.output_config.effort")).map_err(fault))
                .transpose()?
        }
        Some(_) => return Err(fault(format!("{path}.output_config: must be an object"))),
    };
    Ok(SystemTurn {
        text,
        turn_scoped,
        effort,
    })
}

/// The history of a request's `system` and `messages`, whose tools are `tools`.
///
/// # Errors
///
/// Naming the field at fault, for content this server cannot put in the prompt.
pub(super) fn history(
    system: Option<&Value>,
    messages: &[Message],
    tools: &Tools,
) -> Result<History, ParamError> {
    let mut catalog = Catalog::new(tools.tools.as_ref());
    let mut out = Vec::new();
    if let Some(system) = system.filter(|s| !s.is_null()) {
        let text = system_prompt(system).map_err(|message| ParamError {
            param: "system",
            message,
        })?;
        if !text.is_empty() {
            out.push(message_of("system", text));
        }
    }
    if messages.is_empty() {
        return Err(fault("messages: at least one message is required".into()));
    }
    // Anthropic combines consecutive turns of one role into one.
    let mut turn: Option<(Role, Vec<(usize, Block)>)> = None;
    let mut efforts = Efforts::default();
    let last_user = messages.iter().rposition(|m| m.role == "user");
    for (i, message) in messages.iter().enumerate() {
        let role = match message.role.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" => {
                let system = system_turn(i, message)?;
                if let Some(level) = system.effort {
                    efforts.system(level);
                }
                let cleared = system.turn_scoped && last_user.is_some_and(|user| user > i);
                // One that puts nothing in the prompt does not part the turns around it either.
                if !cleared && !system.text.is_empty() {
                    if let Some((open, blocks)) = turn.take() {
                        close(open, blocks, &mut out)?;
                    }
                    out.push(message_of("system", system.text));
                }
                continue;
            }
            other => {
                return Err(fault(format!(
                    "messages.{i}.role: unknown role {:?}; expected user, assistant or system",
                    short_name(other)
                )));
            }
        };
        for (name, value) in [
            ("clear_at", &message.clear_at),
            ("output_config", &message.output_config),
        ] {
            if value.as_ref().is_some_and(|v| !v.is_null()) {
                return Err(fault(format!(
                    "messages.{i}.{name}: only a system message takes it"
                )));
            }
        }
        match role {
            Role::User => efforts.user(&message.content),
            Role::Assistant => efforts.assistant(),
        }
        if let Some((open, blocks)) = turn.take_if(|(open, _)| role != *open) {
            close(open, blocks, &mut out)?;
        }
        let blocks = &mut turn.get_or_insert_with(|| (role, Vec::new())).1;
        read_content(role, i, &message.content, &mut catalog, blocks)?;
    }
    // The template opens a new reply, so a partial one would not be continued.
    match messages.iter().rev().find(|m| m.role != "system") {
        Some(last) if last.role == "user" => {}
        Some(_) => {
            return Err(fault(
                "messages: this server does not continue an assistant message; the conversation \
                 must end with a user message"
                    .into(),
            ));
        }
        // Some templates fail on a history with no user's turn.
        None => {
            return Err(fault(
                "messages: the conversation needs a user message".into(),
            ));
        }
    }
    if let Some((role, blocks)) = turn {
        close(role, blocks, &mut out)?;
    }
    Ok(History {
        messages: out,
        effort: efforts.in_force,
        loaded: catalog.loaded(),
    })
}

/// Add `piece`, from message `i`, to `into`, whose last piece came from message `from`: a new
/// line parts the text of two messages, as nothing parts the blocks of one.
fn join(into: &mut String, from: &mut Option<usize>, i: usize, piece: &str) {
    if piece.is_empty() {
        return;
    }
    if from.is_some_and(|from| from != i) {
        into.push('\n');
    }
    into.push_str(piece);
    *from = Some(i);
}

/// The text of the request's `system`, without the attribution block: it differs between
/// conversations and stands first in the prompt, so no conversation could reuse another's cache.
fn system_prompt(system: &Value) -> Result<String, String> {
    let text = text_only(system, "system")?;
    let Value::Array(blocks) = system else {
        return Ok(text);
    };
    Ok(blocks
        .iter()
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .filter(|text| !is_attribution(text))
        .collect())
}

/// Whether a block of `system` is the attribution line and nothing else.
fn is_attribution(text: &str) -> bool {
    text.starts_with(ATTRIBUTION_PREFIX) && !text.trim_end().contains('\n')
}

fn message_of(role: &str, content: String) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content,
        ..ChatMessage::default()
    }
}

/// Append the messages one turn's blocks make.
fn close(
    role: Role,
    blocks: Vec<(usize, Block)>,
    out: &mut Vec<ChatMessage>,
) -> Result<(), ParamError> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut results: Vec<ChatMessage> = Vec::new();
    let (mut text_from, mut reasoning_from) = (None, None);
    for (i, block) in blocks {
        match block {
            Block::Text(t) => join(&mut text, &mut text_from, i, &t),
            Block::Thinking(t) => join(&mut reasoning, &mut reasoning_from, i, &t),
            Block::ToolUse(call) => calls.push(call),
            Block::ToolResult { id, content } => {
                if !text.is_empty() {
                    return Err(fault(format!(
                        "messages.{i}.content: tool_result blocks must come first in a user turn"
                    )));
                }
                results.push(ChatMessage {
                    tool_call_id: Some(id),
                    ..message_of("tool", content)
                });
            }
        }
    }
    match role {
        Role::User => match results.last_mut() {
            // Text beside tool results goes on the last one: a user message of its own inside a
            // tool loop makes some templates drop the earlier reasoning.
            Some(last) => {
                if !text.is_empty() {
                    if !last.content.is_empty() {
                        last.content.push_str(BESIDE_SEPARATOR);
                    }
                    last.content.push_str(&text);
                }
                out.append(&mut results);
            }
            None => out.push(message_of("user", text)),
        },
        Role::Assistant => out.push(ChatMessage {
            reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
            tool_calls: (!calls.is_empty()).then_some(calls),
            ..message_of("assistant", text)
        }),
    }
    Ok(())
}

/// The blocks of message `i`, a string being one text block.
fn read_content(
    role: Role,
    i: usize,
    content: &Value,
    catalog: &mut Catalog<'_>,
    out: &mut Vec<(usize, Block)>,
) -> Result<(), ParamError> {
    let blocks = match content {
        Value::String(text) => {
            out.push((i, Block::Text(text.clone())));
            return Ok(());
        }
        Value::Array(blocks) => blocks,
        _ => {
            return Err(fault(format!(
                "messages.{i}.content: must be a string or an array of content blocks"
            )));
        }
    };
    for (j, block) in blocks.iter().enumerate() {
        let path = format!("messages.{i}.content.{j}");
        let kind = kind_of(block, &path).map_err(fault)?;
        // An assistant turn takes `text` only of what a user turn can be read from.
        let read = match (role, kind) {
            (Role::User, _) | (_, "text") => readable(kind, block, &path).map_err(fault)?,
            _ => None,
        };
        let block = match (role, kind, read) {
            (_, _, Some(text)) => Block::Text(text),
            (Role::User, "tool_result", None) => tool_result(block, &path, catalog)?,
            (Role::Assistant, "tool_use", None) => tool_use(block, &path)?,
            (Role::Assistant, "thinking", None) => {
                Block::Thinking(string_at(block, "thinking", &path).map_err(fault)?)
            }
            // Another server's encrypted reasoning, which only it can read.
            (Role::Assistant, "redacted_thinking", None) => continue,
            (_, other, None) => {
                return Err(fault(format!(
                    "{path}: a `{}` block is not supported in this turn",
                    short_name(other)
                )));
            }
        };
        out.push((i, block));
    }
    Ok(())
}

/// The text of a block that a user turn and a tool result both take, `None` for any other kind.
fn readable(kind: &str, block: &Value, path: &str) -> Result<Option<String>, String> {
    let text = match kind {
        "text" => string_at(block, "text", path)?,
        "image" => IMAGE_NOTE.into(),
        "document" => documents::document(block, path)?,
        "search_result" => documents::search_result(block, path)?,
        _ => return Ok(None),
    };
    Ok(Some(text))
}

fn kind_of<'a>(block: &'a Value, path: &str) -> Result<&'a str, String> {
    block
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{path}.type: a content block needs a string `type`"))
}

fn string_at(block: &Value, key: &str, path: &str) -> Result<String, String> {
    block
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{path}.{key}: must be a string"))
}

fn non_empty_at(block: &Value, key: &str, path: &str) -> Result<String, ParamError> {
    match string_at(block, key, path) {
        Ok(s) if !s.is_empty() => Ok(s),
        _ => Err(fault(format!("{path}.{key}: must be a non-empty string"))),
    }
}

/// Content that may hold text only: `system`, and a system message.
fn text_only(content: &Value, path: &str) -> Result<String, String> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let mut text = String::new();
            for (j, block) in blocks.iter().enumerate() {
                let path = format!("{path}.{j}");
                let kind = kind_of(block, &path)?;
                if kind != "text" {
                    return Err(format!(
                        "{path}: a `{}` block is not supported here",
                        short_name(kind)
                    ));
                }
                text.push_str(&string_at(block, "text", &path)?);
            }
            Ok(text)
        }
        _ => Err(format!(
            "{path}: must be a string or an array of text blocks"
        )),
    }
}

fn tool_use(block: &Value, path: &str) -> Result<Block, ParamError> {
    let id = non_empty_at(block, "id", path)?;
    let name = non_empty_at(block, "name", path)?;
    let arguments = match block.get("input") {
        Some(input @ Value::Object(_)) => input.clone(),
        _ => return Err(fault(format!("{path}.input: must be an object"))),
    };
    Ok(Block::ToolUse(ToolCall {
        name,
        arguments,
        id: Some(id),
        arguments_not_json: false,
    }))
}

/// Whether a tool result says its call failed: by `is_error`, or by the `status` that replaces
/// it. A call that is still `running` would be answered again later, which is not supported.
fn failed(block: &Value, path: &str) -> Result<bool, ParamError> {
    let is_error = block.get("is_error").filter(|v| !v.is_null());
    let Some(status) = block.get("status").filter(|v| !v.is_null()) else {
        return match is_error {
            None => Ok(false),
            Some(Value::Bool(failed)) => Ok(*failed),
            Some(_) => Err(fault(format!("{path}.is_error: must be true or false"))),
        };
    };
    if is_error.is_some() {
        return Err(fault(format!(
            "{path}.status: cannot be sent together with is_error"
        )));
    }
    match status.as_str() {
        Some("completed") => Ok(false),
        Some("failed") => Ok(true),
        Some("running") => Err(fault(format!(
            "{path}.status: a tool call that is still running is not supported by this server"
        ))),
        _ => Err(fault(format!("{path}.status: must be completed or failed"))),
    }
}

fn tool_result(block: &Value, path: &str, catalog: &mut Catalog<'_>) -> Result<Block, ParamError> {
    let id = non_empty_at(block, "tool_use_id", path)?;
    let mut content = match block.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => {
            let mut text = String::new();
            let mut references = References::default();
            for (k, inner) in blocks.iter().enumerate() {
                let path = format!("{path}.content.{k}");
                let kind = kind_of(inner, &path).map_err(fault)?;
                if kind == "tool_reference" {
                    let name = non_empty_at(inner, "tool_name", &path)?;
                    references.add(&name, catalog);
                    continue;
                }
                references.write_into(&mut text);
                let Some(piece) = readable(kind, inner, &path).map_err(fault)? else {
                    return Err(fault(format!(
                        "{path}: a `{}` block is not supported in a tool result",
                        short_name(kind)
                    )));
                };
                text.push_str(&piece);
            }
            references.write_into(&mut text);
            text
        }
        Some(_) => {
            return Err(fault(format!(
                "{path}.content: must be a string or an array of content blocks"
            )));
        }
    };
    if failed(block, path)? {
        content.insert_str(0, ERROR_PREFIX);
    }
    Ok(Block::ToolResult { id, content })
}
