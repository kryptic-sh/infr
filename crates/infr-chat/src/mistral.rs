//! Mistral chat-template adaptation: normalizing client-minted tool-call IDs (`call_...`,
//! `toolu_...`, etc.) deterministically to 9-character ASCII alphanumeric IDs when rendering a
//! Mistral template that requires them.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use std::time::Instant;

use serde_json::{Value, json};

use crate::ThinkingVars;
use crate::markers::Marker;
use crate::probe::{self, ProbeError};
use crate::template::render_probe_of;

/// Length and alphabet Mistral's chat templates require of every tool-call ID.
const TOOL_CALL_ID_LEN: usize = 9;
const TOOL_CALL_ID_ALPHABET: &[u8] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// Probe IDs: one rejected by every 9-char / alphanumeric check, one accepted by all of them.
const PROBE_INVALID_ID: &str = "call_1";
const PROBE_VALID_ID: &str = "a1B2c3D4e";

/// Whether each Mistral template refuses non-9-char-alphanumeric tool-call IDs.
static REQUIRES_NINE_CHAR_ID: LazyLock<probe::Cache<bool>> = LazyLock::new(Default::default);

/// Whether `template` writes Mistral's tool-calling / tool-result tokens.
fn template_is_mistral_tools(template: &str) -> bool {
    template.contains(Marker::ToolCalls.token_text())
        || template.contains(Marker::CallId.token_text())
        || template.contains("[TOOL_RESULTS]")
}

/// Whether `id` already satisfies Mistral's 9-character ASCII alphanumeric constraint.
fn is_valid_id(id: &str) -> bool {
    id.len() == TOOL_CALL_ID_LEN && id.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// Deterministic 9-character ASCII alphanumeric hash of `(raw, attempt)` (FNV-1a + SplitMix64).
fn hash_id(raw: &str, attempt: usize) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in raw.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if attempt != 0 {
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
        for b in (attempt as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;

    let base = TOOL_CALL_ID_ALPHABET.len() as u64;
    (0..TOOL_CALL_ID_LEN)
        .map(|_| {
            let c = TOOL_CALL_ID_ALPHABET[(h % base) as usize] as char;
            h /= base;
            c
        })
        .collect()
}

/// Whether `template` requires 9-character alphanumeric tool-call IDs: `[CALL_ID]` templates
/// always use that shape, and other Mistral templates are probed once and cached.
fn requires_nine_char_alphanumeric_ids(template: &str) -> bool {
    if !template_is_mistral_tools(template) {
        return false;
    }
    if template.contains(Marker::CallId.token_text()) {
        return true;
    }
    let found = probe::cached(
        &REQUIRES_NINE_CHAR_ID,
        template,
        Instant::now(),
        |id: &str, deadline| {
            let vars = ThinkingVars::flag(true);
            render_probe_of(
                template,
                probe_conversation(id),
                Value::Null,
                vars,
                deadline,
            )
        },
        |render| match render(PROBE_INVALID_ID) {
            Ok(_) => Ok(false),
            Err(ProbeError::NoAnswer) => Err(ProbeError::NoAnswer),
            Err(ProbeError::Raised(_) | ProbeError::Failed) => render(PROBE_VALID_ID).map(|_| true),
        },
    );
    found == Some(true)
}

fn probe_conversation(id: &str) -> Vec<Value> {
    vec![
        json!({"role": "user", "content": "hi"}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": id,
                "type": "function",
                "function": {"name": "infr_probe_tool", "arguments": {}},
            }],
        }),
        json!({
            "role": "tool",
            "tool_call_id": id,
            "name": "infr_probe_tool",
            "content": "ok",
        }),
    ]
}

fn visit_ids(msg: &Value, mut f: impl FnMut(&str)) {
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                f(id);
            }
        }
    }
    if let Some(id) = msg.get("tool_call_id").and_then(Value::as_str) {
        f(id);
    }
}

fn visit_ids_mut(msg: &mut Value, mut f: impl FnMut(&mut String)) {
    let Some(obj) = msg.as_object_mut() else {
        return;
    };
    if let Some(Value::Array(calls)) = obj.get_mut("tool_calls") {
        for call in calls {
            if let Some(Value::String(id)) = call.get_mut("id") {
                f(id);
            }
        }
    }
    if let Some(Value::String(id)) = obj.get_mut("tool_call_id") {
        f(id);
    }
}

/// Normalize client-minted tool-call IDs (`call_...`, `toolu_...`, etc.) in `messages`
/// deterministically to 9-character ASCII alphanumeric IDs when `template` is a Mistral template
/// that requires them.
///
/// Preserves a strict 1-to-1 mapping across assistant `tool_calls[*].id` and `tool` /
/// `tool_result` `tool_call_id` fields in the conversation, never mutates already-valid 9-char
/// ASCII alphanumeric IDs, and leaves non-Mistral templates untouched.
pub fn adapt_messages(template: &str, messages: &mut [Value]) {
    if !template_is_mistral_tools(template) {
        return;
    }
    let mut has_invalid = false;
    for msg in messages.iter() {
        visit_ids(msg, |id| {
            if !is_valid_id(id) {
                has_invalid = true;
            }
        });
        if has_invalid {
            break;
        }
    }
    if !has_invalid || !requires_nine_char_alphanumeric_ids(template) {
        return;
    }
    normalize_messages(messages);
}

fn normalize_messages(messages: &mut [Value]) {
    let mut used = HashSet::new();
    for msg in messages.iter() {
        visit_ids(msg, |id| {
            if is_valid_id(id) {
                used.insert(id.to_owned());
            }
        });
    }
    let mut mapped: HashMap<String, String> = HashMap::new();
    for msg in messages.iter_mut() {
        visit_ids_mut(msg, |id| {
            if is_valid_id(id) {
                return;
            }
            let replacement = mapped.entry(id.clone()).or_insert_with(|| {
                let mut attempt = 0usize;
                loop {
                    let candidate = hash_id(id, attempt);
                    if used.insert(candidate.clone()) {
                        return candidate;
                    }
                    attempt += 1;
                }
            });
            replacement.clone_into(id);
        });
    }
}

#[cfg(test)]
#[path = "mistral_tests.rs"]
mod tests;
