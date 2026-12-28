//! System messages inside a conversation: whether a chat template takes one where it stands, and
//! the fold into the turn beside it where it does not. A `developer` message is one too: it is
//! handled as a system message.
//!
//! Which a template does is learnt by rendering it, never from the model's name, as
//! [`thinking_support`](crate::thinking_support) learns its variables.

use std::sync::LazyLock;
use std::time::Instant;

use serde_json::{Value, json};

use crate::probe::{self, ProbeError};
use crate::template::render_probe_of;
use crate::{ChatMessage, RenderError, ThinkingVars};

/// What the probe's assistant turn reasoned, for a template that asks for some.
const REASONING: &str = "infr-probe-reasoning";

/// The probe's conversation, each turn's role and text. The texts are unlike anything a template
/// writes by itself.
const CONVERSATION: [(&str, &str); 5] = [
    ("user", "infr-probe-first-question"),
    (SYSTEM, "infr-probe-first-note"),
    ("assistant", "infr-probe-answer"),
    ("user", "infr-probe-second-question"),
    (SYSTEM, "infr-probe-second-note"),
];

const SYSTEM: &str = "system";

/// What opens and closes a folded system message, which tells the model whose text it is.
const FOLD_OPEN: &str = "<system>\n";
const FOLD_CLOSE: &str = "\n</system>";

/// Between a folded system message and the text of the turn it is folded into.
const FOLD_SEPARATOR: &str = "\n\n";

type Cache = probe::Cache<bool>;

static CACHE: LazyLock<Cache> = LazyLock::new(Cache::default);

/// Whether `template` renders a system message that follows other turns where it stands, probed
/// once and kept. One that raises on it, drops it or moves it does not take it.
///
/// `None` when the probe did not finish: the template does not render the probe's conversation
/// without the system messages either, or a render got no answer in time.
///
/// Only `system` is asked about. A template with `<|channel|>` markers gets `developer` as it
/// is (see [`render_template`](crate::render_template)), so one that takes a later `system`
/// message and drops a later `developer` one is taken to take both.
pub fn takes_later_system(template: &str) -> Option<bool> {
    takes_in(&CACHE, template, Instant::now(), |systems, deadline| {
        let vars = ThinkingVars::flag(true);
        render_probe_of(template, conversation(systems), vars, deadline)
    })
}

/// The probe's conversation, with its system messages or without them.
fn conversation(systems: bool) -> Vec<Value> {
    CONVERSATION
        .iter()
        .filter(|(role, _)| systems || *role != SYSTEM)
        .map(|(role, content)| {
            let mut turn = json!({"role": role, "content": content});
            if *role == "assistant" {
                turn["reasoning_content"] = REASONING.into();
            }
            turn
        })
        .collect()
}

/// [`takes_later_system`] over `cache` at the instant `now`, rendering with `render`, which is
/// told whether the conversation holds its system messages (see [`probe::cached`]).
fn takes_in(
    cache: &Cache,
    template: &str,
    now: Instant,
    render: impl FnMut(bool, Instant) -> Result<String, RenderError>,
) -> Option<bool> {
    probe::cached(cache, template, now, render, |render| {
        match render(true) {
            Ok(prompt) => Ok(all_in_place(&prompt)),
            Err(ProbeError::NoAnswer) => Err(ProbeError::NoAnswer),
            // The system messages are what it refused only where it renders the rest.
            Err(ProbeError::Raised(_) | ProbeError::Failed) => render(false).map(|_| false),
        }
    })
}

/// Whether `prompt` holds every text of the probe's conversation, first seen in its order.
fn all_in_place(prompt: &str) -> bool {
    let places: Option<Vec<usize>> = CONVERSATION
        .iter()
        .map(|(_, text)| prompt.find(text))
        .collect();
    places.is_some_and(|places| places.is_sorted())
}

/// Whether a message of `role` gives the model instructions, as a system message does: `system`,
/// or OpenAI's `developer`.
pub fn is_system_role(role: &str) -> bool {
    matches!(role, SYSTEM | "developer")
}

/// Where a user turn goes that only system messages part from a tool result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UserTurnAfterToolNote {
    /// It is appended to the result, after the note. For a request of an API that makes a tool
    /// result and the text after it one user turn, as Anthropic's Messages API does: kept
    /// apart they would be two user turns in a row, which a template that counts roles raises
    /// on.
    JoinsToolResult,
    /// It stays a turn of its own, and the note stays with the result: in the result, the
    /// user's words would read as the tool's output.
    StaysApart,
}

/// `messages` for a template that takes a system message only at the start: each later one is
/// folded, between `<system>` tags, into the turn beside it, so that what was rendered of the
/// turns before stays as it was.
///
/// The system messages ([`is_system_role`]) that open the conversation become one, of the
/// first one's role. A later one without text is left out. One after a user turn or a tool
/// result is appended to it. One after an assistant turn goes in front of the user turn or
/// tool result that follows, and is a user turn of its own where another assistant turn
/// follows or the conversation ends. A user turn that only system messages part from a user
/// turn joins it, and so do the user turns that directly follow a joined one; `after_tool` says
/// whether one they part from a tool result joins that too.
pub fn fold_system_messages(
    messages: &[ChatMessage],
    after_tool: UserTurnAfterToolNote,
) -> Vec<ChatMessage> {
    // Whether a user turn that system messages part from a turn of `role` is appended to it.
    let takes_user = |role: &str| match after_tool {
        UserTurnAfterToolNote::JoinsToolResult => is_input(role),
        UserTurnAfterToolNote::StaysApart => role == "user",
    };
    let opening = messages
        .iter()
        .take_while(|m| is_system_role(&m.role))
        .count();
    let (opening, rest) = messages.split_at(opening);
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    for message in opening {
        match out.last_mut() {
            Some(first) => append(&mut first.content, &message.content),
            None => out.push(message.clone()),
        }
    }
    // Folded blocks that wait for a turn to go in front of.
    let mut waiting = String::new();
    // Whether the last message of `out` has had a system message folded onto it.
    let mut parted = false;
    for message in rest {
        let takes_input = out.last().is_some_and(|m| is_input(&m.role));
        if is_system_role(&message.role) {
            if message.content.is_empty() {
                continue;
            }
            let block = format!("{FOLD_OPEN}{}{FOLD_CLOSE}", message.content);
            match out.last_mut() {
                Some(last) if takes_input => {
                    append(&mut last.content, &block);
                    parted = true;
                }
                _ => append(&mut waiting, &block),
            }
            continue;
        }
        if let Some(last) = out
            .last_mut()
            .filter(|last| parted && message.role == "user" && takes_user(&last.role))
        {
            append(&mut last.content, &message.content);
            continue;
        }
        parted = false;
        // Held past it, the block would be out of order, and two assistant turns in a row.
        if message.role == "assistant" {
            out.extend(waiting_turn(&mut waiting));
        }
        let mut message = message.clone();
        if is_input(&message.role) && !waiting.is_empty() {
            let mut content = std::mem::take(&mut waiting);
            append(&mut content, &message.content);
            message.content = content;
        }
        out.push(message);
    }
    // No turn followed to go in front of: kept as a turn of its own rather than lost.
    out.extend(waiting_turn(&mut waiting));
    out
}

/// The blocks that wait, as a user turn of their own; `None` where none do.
fn waiting_turn(waiting: &mut String) -> Option<ChatMessage> {
    (!waiting.is_empty()).then(|| ChatMessage {
        role: "user".into(),
        content: std::mem::take(waiting),
        ..ChatMessage::default()
    })
}

/// Whether a turn of `role` is what the model is told, not what it said.
fn is_input(role: &str) -> bool {
    matches!(role, "user" | "tool")
}

fn append(into: &mut String, piece: &str) {
    if !into.is_empty() && !piece.is_empty() {
        into.push_str(FOLD_SEPARATOR);
    }
    into.push_str(piece);
}

#[cfg(test)]
#[path = "system_turns_tests.rs"]
mod tests;
