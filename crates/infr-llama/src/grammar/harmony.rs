//! Harmony's replies as lark: a call is `<|channel|>commentary to=functions.NAME
//! <|constrain|>json<|message|>{…}`, and an answer `<|channel|>final<|message|>…`. The markers are
//! control tokens, which no byte literal matches, so they are named by id. A reply ends at any
//! end-of-generation token once the grammar is complete.

use std::fmt::Write;

use anyhow::{Result, anyhow};
use infr_chat::{Marker, MarkerIds};
use serde_json::Value;
use tokenizers::Tokenizer;

use super::GrammarRejected;
use super::request::{call_schema, object_schema, with_json_options};
use super::shape;

pub(super) struct HarmonyCalls {
    /// `<|channel|>`'s token, which opens a message.
    pub(super) channel: String,
    /// `<|message|>`'s token, which opens a body.
    pub(super) message: String,
    /// The rule `call`: what follows `to=functions.`, a tool's name, its content type and the
    /// arguments.
    pub(super) rules: String,
}

impl HarmonyCalls {
    pub(super) fn new(tools: &Value, tokenizer: &Tokenizer) -> Result<Self> {
        // The same refusals and size bounds as every other call grammar, over all the tools.
        call_schema(tools)?;
        let ids = MarkerIds::of(tokenizer);
        let token = |marker: Marker| {
            ids.as_ref()
                .and_then(|ids| ids.id(marker))
                .map(|id| format!("<[{id}]>"))
                .ok_or_else(|| anyhow!("the vocabulary has no {} token", marker.token_text()))
        };
        let channel = token(Marker::Channel)?;
        let message = token(Marker::Message)?;
        let constrain = token(Marker::Constrain)?;
        let mut names = Vec::new();
        let mut rules = String::new();
        for (i, tool) in tools.as_array().into_iter().flatten().enumerate() {
            // `call_schema` has checked that both are there.
            let name = tool["function"]["name"].as_str().unwrap_or_default();
            // A header's words end at whitespace, and a marker character never reaches the
            // reply's reader from its text.
            if name.is_empty()
                || name.contains(char::is_whitespace)
                || infr_chat::strip_markers(name) != name
            {
                return Err(GrammarRejected::tools(
                    "a tool's `function.name` is empty, holds whitespace or holds a reserved \
                     noncharacter",
                ));
            }
            let mut params = object_schema(tool["function"].get("parameters"))?;
            shape::drop_dialect(&mut params);
            let params = with_json_options(&params);
            shape::check_shape(&params).map_err(|r| GrammarRejected::tools(r.message))?;
            names.push(format!("call{i}"));
            // Writing into a `String` cannot fail.
            let _ = writeln!(
                rules,
                "call{i}: {name} \" \" {constrain} \"json\" {message} %json {params}",
                name = serde_json::to_string(name)?,
                params = serde_json::to_string(&params)?,
            );
        }
        if names.is_empty() {
            return Err(GrammarRejected::tools("`tools` has no tool to call"));
        }
        let _ = writeln!(rules, "call: {}", names.join(" | "));
        Ok(Self {
            channel,
            message,
            rules,
        })
    }
}

#[cfg(test)]
#[path = "harmony_tests.rs"]
mod tests;
