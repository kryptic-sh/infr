//! Splitting a reply into reasoning and answer: Gemma 4's channel markers, and `<think>`.

use serde_json::{Value, json};

use crate::markers::Marker;
use crate::stream::think_gate::{LeadingThink, leading_think};

/// The marker that begins the final-answer channel.
const FINAL_MARK: &str = "<channel|>";

/// All marker substrings that should be stripped when cleaning channel text.
const MARKERS: &[&str] = &[
    "<|channel>thought",
    "<|channel|>thought",
    "<|channel>",
    "<channel|>",
    "<|channel|>",
];

fn strip_markers(s: &str) -> String {
    let mut out = s.to_owned();
    for m in MARKERS {
        out = out.replace(m, "");
    }
    // Trim leading newlines / whitespace (mirrors Python lstrip("\n").strip())
    out.trim_start_matches('\n').trim().to_owned()
}

/// Split cumulative model output into `(reasoning, content)`.
///
/// Reasoning = text before `<channel|>` (markers stripped).
/// Content   = text after  `<channel|>` (markers stripped).
/// If the marker is absent, reasoning = full stripped text, content = `""`.
pub fn split_channels(full: &str) -> (String, String) {
    if let Some(idx) = full.find(FINAL_MARK) {
        let head = &full[..idx];
        let tail = &full[idx + FINAL_MARK.len()..];
        (strip_markers(head), strip_markers(tail))
    } else {
        (strip_markers(full), String::new())
    }
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Format-aware reasoning split: Gemma 4's channel output (`<|channel>thought…<channel|>`, the
/// DiffusionGemma and E2B templates') goes through [`split_channels`], everything else through
/// [`split_think`]. Harmony, which also has channels, is another format ([`crate::OutputFormat`])
/// that only [`crate::ChatStream`] reads. Batch helper; live
/// streaming (`infr run` display, `infr serve` deltas) and REPL history use [`crate::ChatStream`].
pub fn split_reasoning(text: &str, thinking: bool) -> (String, String) {
    if MARKERS.iter().any(|m| text.contains(m)) {
        split_channels(text)
    } else {
        split_think(text, thinking)
    }
}

/// Split output into `(reasoning, content)` on the `<think>…</think>` markers Qwen3/DeepSeek-R1
/// emit — stripping EVERY reasoning span, not just the first (a constrained/looped turn can emit
/// several). Handles the prefilled-`<think>` case where the open marker was added by the template
/// (output then starts mid-reasoning and only the close marker appears) and an unterminated open
/// (truncated turn — the tail is reasoning). No marker ⇒ all content, empty reasoning. Batch
/// `<think>` helper; live streaming (`infr run` display, `infr serve` deltas) and REPL history use
/// [`crate::ChatStream`].
///
/// `thinking` is whether thinking was on for the request, as for [`crate::ChatStream::new`]: off,
/// only a `<think>` the text opens with (after whitespace) is reasoning, the one block up to its
/// `</think>` (or the end); everything else, a later `<think>` or a stray `</think>` included, is
/// content, as the stream shows it.
pub fn split_think(text: &str, thinking: bool) -> (String, String) {
    if !thinking {
        let LeadingThink::At(open) = leading_think(text) else {
            return (String::new(), text.trim().to_owned());
        };
        let rest = &text[open + THINK_OPEN.len()..];
        let (reasoning, after) = match rest.find(THINK_CLOSE) {
            Some(c) => (&rest[..c], &rest[c + THINK_CLOSE.len()..]),
            None => (rest, ""),
        };
        let content = format!("{}{after}", &text[..open]);
        return (reasoning.trim().to_owned(), content.trim().to_owned());
    }
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut rest = text;
    while !rest.is_empty() {
        let open = rest.find(THINK_OPEN);
        let close = rest.find(THINK_CLOSE);
        match (open, close) {
            // Close before (or without) an open: prefilled-`<think>` — the head is reasoning.
            // `trim_start_matches` tolerates a stray duplicate open marker.
            (o, Some(c)) if o.is_none_or(|o| c < o) => {
                reasoning.push_str(rest[..c].trim_start_matches(THINK_OPEN));
                rest = &rest[c + THINK_CLOSE.len()..];
            }
            // Open..close pair (the guard above rules out c < o).
            (Some(o), Some(c)) => {
                content.push_str(&rest[..o]);
                reasoning.push_str(&rest[o + THINK_OPEN.len()..c]);
                rest = &rest[c + THINK_CLOSE.len()..];
            }
            // Open with no close (truncated / max tokens) — the tail is reasoning.
            (Some(o), None) => {
                content.push_str(&rest[..o]);
                reasoning.push_str(&rest[o + THINK_OPEN.len()..]);
                rest = "";
            }
            (None, None) => {
                content.push_str(rest);
                rest = "";
            }
            (None, Some(_)) => unreachable!("the first arm takes a close with no open before it"),
        }
    }
    (reasoning.trim().to_owned(), content.trim().to_owned())
}

/// For a template that takes reasoning as `thinking` content blocks between `[THINK]` markers,
/// move each assistant message's `reasoning_content` into such a block, ahead of its text.
pub fn replay_thinking_blocks(template: &str, messages: &mut [Value]) {
    if !(template.contains(Marker::Think.token_text()) && template.contains("'thinking'")) {
        return;
    }
    for message in messages {
        let Some(obj) = message.as_object_mut() else {
            continue;
        };
        if obj.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(Value::String(reasoning)) = obj.remove("reasoning_content") else {
            continue;
        };
        if reasoning.is_empty() {
            continue;
        }
        let mut blocks = vec![json!({"type": "thinking", "thinking": reasoning})];
        match obj.remove("content") {
            Some(Value::String(text)) if !text.is_empty() => {
                blocks.push(json!({"type": "text", "text": text}));
            }
            Some(Value::Array(parts)) => blocks.extend(parts),
            _ => {}
        }
        obj.insert("content".into(), Value::Array(blocks));
    }
}

#[cfg(test)]
#[path = "reasoning_tests.rs"]
mod tests;
