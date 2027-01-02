//! OpenAI's harmony format, which gpt-oss speaks: telling its templates apart and what their
//! history takes. A reply is read by `stream::harmony`.

use std::sync::LazyLock;
use std::time::Instant;

use serde_json::{Value, json};

use crate::probe;
use crate::template::render_probe_of;
use crate::{Marker, ThinkingVars};

/// The mark a template of LLM-jp's carries. It writes harmony's markers in a dialect of its own,
/// with a space after them, which llama.cpp reads with a handler of its own and infr not at all.
const LLM_JP_DIALECT: &str = "chat_format=llm-jp-harmony-v1";

/// The names the probe's two calls are told apart by.
const PROBE_CALLS: [&str; 2] = ["infr-probe-first-call", "infr-probe-second-call"];

/// Their ids, which a template may write and which say nothing of the calls it renders.
const PROBE_IDS: [&str; 2] = ["infr-probe-id-a", "infr-probe-id-b"];

/// Whether each template renders one call of a message alone.
static ONE_CALL: LazyLock<probe::Cache<bool>> = LazyLock::new(Default::default);

/// Whether `template` writes harmony's messages.
pub fn template_is_harmony(template: &str) -> bool {
    !template.contains(LLM_JP_DIALECT)
        && [Marker::Start, Marker::Channel, Marker::Message]
            .iter()
            .all(|m| template.contains(m.token_text()))
}

/// Puts the history of a harmony `template` where it reads it, as llama.cpp's
/// `common_chat_params_init_gpt_oss` does: an assistant message's `reasoning_content` is copied
/// to `thinking`, and such a message that made calls loses its `content`.
///
/// One thing more: gpt-oss's template renders only the first of a message's calls. For a
/// template that does, a message with several becomes one message per call, each followed by the
/// result that answers it.
pub fn adapt_messages(template: &str, messages: &mut Vec<Value>) {
    if !template_is_harmony(template) {
        return;
    }
    if messages.iter().any(|m| calls_of(m.get("tool_calls")) > 1) && reads_one_call(template) {
        split_calls(messages);
    }
    for message in messages {
        let Some(obj) = message.as_object_mut() else {
            continue;
        };
        // An empty one is none: it would cost a message with calls its content.
        let Some(reasoning) = obj
            .get("reasoning_content")
            .filter(|r| r.as_str().is_some_and(|text| !text.is_empty()))
        else {
            continue;
        };
        let reasoning = reasoning.clone();
        obj.insert("thinking".into(), reasoning);
        if calls_of(obj.get("tool_calls")) > 0 {
            obj.remove("content");
        }
    }
}

/// Gives each tool of a harmony `template` the `description` it writes unguarded, empty where
/// the request has none, as llama.cpp does.
pub fn adapt_tools(template: &str, tools: &mut Value) {
    if !template_is_harmony(template) {
        return;
    }
    for tool in tools.as_array_mut().into_iter().flatten() {
        if let Some(function) = tool.get_mut("function").and_then(Value::as_object_mut)
            && function.get("description").is_none_or(Value::is_null)
        {
            function.insert("description".into(), "".into());
        }
    }
}

/// Whether `template`, rendering a message with two calls, leaves one out. So taken where the
/// probe did not finish too: splitting for a template that renders both loses no call, and not
/// splitting for one that does not loses all but the first.
fn reads_one_call(template: &str) -> bool {
    let found = probe::cached(
        &ONE_CALL,
        template,
        Instant::now(),
        |(), deadline| {
            let vars = ThinkingVars::flag(true);
            render_probe_of(template, probe_conversation(), Value::Null, vars, deadline)
        },
        |render| render(()).map(|prompt| !PROBE_CALLS.iter().all(|name| prompt.contains(name))),
    );
    found != Some(false)
}

/// A turn that made two calls, and their results.
fn probe_conversation() -> Vec<Value> {
    let calls: Vec<Value> = PROBE_CALLS
        .iter()
        .zip(PROBE_IDS)
        .map(|(name, id)| {
            json!({"id": id, "type": "function",
            "function": {"name": name, "arguments": {}}})
        })
        .collect();
    let mut turns = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "", "tool_calls": calls}),
    ];
    turns.extend(
        PROBE_IDS
            .iter()
            .map(|id| json!({"role": "tool", "tool_call_id": id, "content": "done"})),
    );
    turns
}

fn calls_of(calls: Option<&Value>) -> usize {
    calls.and_then(Value::as_array).map_or(0, Vec::len)
}

/// Each message with several calls as that many messages of one call: the first keeps what else
/// the message held. The `tool` messages that follow are shared out by `tool_call_id`; a result
/// whose id names none of the calls goes to the next call in order.
fn split_calls(messages: &mut Vec<Value>) {
    let mut out = Vec::with_capacity(messages.len());
    let mut rest = std::mem::take(messages).into_iter().peekable();
    while let Some(mut message) = rest.next() {
        if calls_of(message.get("tool_calls")) < 2 {
            out.push(message);
            continue;
        }
        let mut results = Vec::new();
        while let Some(result) =
            rest.next_if(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
        {
            results.push(result);
        }
        let Some(Value::Array(calls)) = message.get_mut("tool_calls").map(Value::take) else {
            unreachable!("the message has several calls")
        };
        let ids: Vec<String> = calls.iter().filter_map(|c| id_of(c, "id")).collect();
        for (i, call) in calls.into_iter().enumerate() {
            let id = id_of(&call, "id");
            let mut turn = if i == 0 {
                message.clone()
            } else {
                serde_json::json!({"role": "assistant", "content": ""})
            };
            turn["tool_calls"] = Value::Array(vec![call]);
            out.push(turn);
            let answer = id
                .and_then(|id| {
                    results
                        .iter()
                        .position(|r| id_of(r, "tool_call_id").as_ref() == Some(&id))
                })
                .or_else(|| {
                    results
                        .iter()
                        .position(|r| id_of(r, "tool_call_id").is_none_or(|id| !ids.contains(&id)))
                });
            if let Some(at) = answer {
                out.push(results.remove(at));
            }
        }
        out.append(&mut results);
    }
    *messages = out;
}

fn id_of(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_owned)
}

#[cfg(test)]
#[path = "harmony_tests.rs"]
mod tests;
