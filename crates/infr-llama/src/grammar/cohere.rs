//! Cohere2MoE's calls and answers as lark (North Code): `<|START_ACTION|>` then an array of
//! `{"tool_call_id": …, "tool_name": NAME, "parameters": {…}}` objects then `<|END_ACTION|>`, and a
//! `response_format` answer as its JSON between `<|START_TEXT|>` and `<|END_TEXT|>`.
//!
//! The markers are control tokens, which no byte literal matches, so they are named by id, as
//! harmony's and Mistral's are. The calls' array is one `%json` schema over the request's tools —
//! one alternative per tool, its keys declared in the order the template writes them
//! (`tool_call_id` optional, then `tool_name`, then `parameters`), which `mskr` compiles into that
//! same order — so a call is a well-formed array of conforming objects and nothing else.
//!
//! Every reply this grammar writes ends at the format's own end marker (`<|END_ACTION|>`,
//! `<|END_TEXT|>`), after which it has nothing more to write: generation then stops on the
//! vocabulary's end-of-generation token, as it does for every other marked format's grammar. So the
//! format's turn terminator `<|END_OF_TURN_TOKEN|>` is never written under a constraint and needs
//! no place in the grammar. `<|END_TEXT|>` is a terminal here, named by token id, rather than a
//! stop: a constrained reply ends there and accepts nothing after it, while a FREE reply is read
//! leniently — its text block may be followed by an action block — so stopping on `<|END_TEXT|>`
//! would truncate one.

use anyhow::{Result, anyhow};
use infr_chat::{Marker, MarkerIds};
use mskr::Grammar;
use serde_json::{Value, json};
use tknz::Tokenizer;

use super::request::{
    call_schema, drop_dialect, object_schema, relocate_refs, validate_tool_schema,
};
use super::{GrammarRejected, JSON_WHITESPACE};

/// One Cohere2MoE request's grammars: the tokens of its markers, and its calls' array as a JSON
/// schema.
pub(super) struct CohereCalls {
    /// `<|START_TEXT|>`'s token, which opens an answer.
    text_start: String,
    /// `<|END_TEXT|>`'s token, which closes it.
    text_end: String,
    /// `<|START_ACTION|>`'s token, which opens the calls' array.
    action_start: String,
    /// `<|END_ACTION|>`'s token, which closes it.
    action_end: String,
    /// The calls' array, as `%json`'s schema text.
    calls: String,
}

impl CohereCalls {
    /// The grammars for a request declaring `tools`: one call, or — with `single_tool_call` off,
    /// `parallel_tool_calls` allowing it — several.
    pub(super) fn new(
        tools: &Value,
        tokenizer: &Tokenizer,
        single_tool_call: bool,
    ) -> Result<Self> {
        // The same refusals and size bounds as every other call grammar, over all the tools.
        call_schema(tools)?;
        let ids = MarkerIds::of(tokenizer);
        let token = |marker: Marker| {
            ids.as_ref()
                .and_then(|ids| ids.id(marker))
                .map(|id| format!("<[{id}]>"))
                .ok_or_else(|| anyhow!("the vocabulary has no {} token", marker.token_text()))
        };
        let mut alts = Vec::new();
        for (i, tool) in tools.as_array().into_iter().flatten().enumerate() {
            // `call_schema` has checked that both are there.
            let name = tool["function"]["name"].as_str().unwrap_or_default();
            // What the reply's reader cannot give back: a name is never empty, and a marker
            // character never reaches it from the reply's text.
            if name.is_empty() || infr_chat::strip_markers(name) != name {
                return Err(GrammarRejected::tools(
                    "a tool's `function.name` is empty or holds a reserved noncharacter",
                ));
            }
            let mut params = object_schema(tool["function"].get("parameters"))?;
            // Validate as the client wrote it, with its own dialect and root-relative references…
            validate_tool_schema(&params)?;
            // …then move its local references to where `parameters` sits inside this array…
            relocate_refs(
                &mut params,
                &format!("/items/anyOf/{i}/properties/parameters"),
            );
            // …and drop the root `$schema` so it can sit below the array schema's root.
            drop_dialect(&mut params);
            alts.push(json!({
                "type": "object",
                "properties": {
                    // Declared in the order the model writes them: a `mskr` object grammar emits
                    // its properties in declaration order, so that is the one order a call takes.
                    "tool_call_id": { "anyOf": [{ "type": "string" }, { "type": "number" }] },
                    "tool_name": { "const": name },
                    "parameters": params,
                },
                "required": ["tool_name", "parameters"],
                "additionalProperties": false,
            }));
        }
        if alts.is_empty() {
            return Err(GrammarRejected::tools("`tools` has no tool to call"));
        }
        let mut array = json!({"type": "array", "items": {"anyOf": alts}, "minItems": 1});
        if single_tool_call {
            array["maxItems"] = json!(1);
        }
        Ok(Self {
            text_start: token(Marker::TextStart)?,
            text_end: token(Marker::TextEnd)?,
            action_start: token(Marker::ActionStart)?,
            action_end: token(Marker::ActionEnd)?,
            calls: serde_json::to_string(&array)?,
        })
    }

    /// The forced-call grammar: the calls' array and its end marker. The `<|START_ACTION|>` opener
    /// is the prompt's call primer (`OutputFormat::call_primer`), so this starts after it.
    pub(super) fn forced(&self) -> Grammar {
        Grammar::lark(format!(
            "start: call\n\
             call: WS? %json {calls} WS? {end}\n\
             WS: /{ws}/\n",
            calls = self.calls,
            end = self.action_end,
            ws = JSON_WHITESPACE,
        ))
    }

    /// The `response_format` grammar: the answer's JSON inside its text markers, or the calls
    /// inside theirs — the model's choice, the grammar only holding it to one of the two. No
    /// whitespace separates the text markers from the JSON, as in every other format's `reply`
    /// rule; `%json` admits whitespace inside the JSON itself. The `calls` rule keeps `WS?` around
    /// the array, as llama.cpp's tools section has it.
    pub(super) fn response(&self, reply: &str) -> Grammar {
        Grammar::lark(format!(
            "start: reply | calls\n\
             reply: {text_start} %json {reply} {text_end}\n\
             calls: {action_start} WS? %json {calls} WS? {action_end}\n\
             WS: /{ws}/\n",
            text_start = self.text_start,
            text_end = self.text_end,
            action_start = self.action_start,
            action_end = self.action_end,
            calls = self.calls,
            reply = reply,
            ws = JSON_WHITESPACE,
        ))
    }

    /// The calls branch on its own: a combined grammar that fails says whether the calls are what
    /// it failed on, and so what a request's tools are blamed for.
    pub(super) fn alone(&self) -> Grammar {
        Grammar::lark(format!(
            "start: calls\n\
             calls: {action_start} WS? %json {calls} WS? {action_end}\n\
             WS: /{ws}/\n",
            action_start = self.action_start,
            action_end = self.action_end,
            calls = self.calls,
            ws = JSON_WHITESPACE,
        ))
    }
}

#[cfg(test)]
#[path = "cohere_tests.rs"]
mod tests;
