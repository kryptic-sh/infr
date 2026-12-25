//! The grammar a request asks for: forced tool calls ([`ToolConstrainer`]) and
//! `response_format` replies.

use super::{Constraint, ConstraintEnv, GrammarRejected, caps, shape};
use anyhow::{Result, anyhow};
use infr_chat::ToolChoice;
use llguidance::api::TopLevelGrammar;
use serde_json::Value;
use tokenizers::Tokenizer;

/// `e` blamed on the request's `tools` when it is a [`GrammarRejected`]; any other error as is.
fn blame_tools(e: anyhow::Error) -> anyhow::Error {
    match e.downcast::<GrammarRejected>() {
        Ok(r) => GrammarRejected::tools(r.message),
        Err(e) => e,
    }
}

/// Builds the grammar [`Constraint`] that FORCES a valid, schema-conforming tool call, for
/// `tool_choice` values that require one (`"required"`, or a named function). Tokenizer-based (no
/// `Llama` needed) so the seam backends share it. Built once per model: the [`ConstraintEnv`] is
/// made on the first request that forces a call and reused after that.
#[derive(Default)]
pub struct ToolConstrainer {
    env: std::sync::OnceLock<std::result::Result<ConstraintEnv, String>>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ToolConstrainer {
    /// The forced tool-call constraint for one request, or `None` for `"auto"`/`"none"`/absent
    /// `tool_choice` — and when `tools` is absent, without reading `tool_choice` at all.
    /// `tokenizer`, `vocab` and `eos_ids` must be the same on every call: they only shape the
    /// environment the first forced request builds.
    pub fn constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        tools: Option<&Value>,
        tool_choice: Option<&ToolChoice>,
    ) -> Result<Option<Constraint>> {
        let Some(grammar) = forced_tool_grammar(tools, tool_choice)? else {
            return Ok(None);
        };
        self.env(tokenizer, vocab, eos_ids)?
            .constraint(grammar)
            .map(Some)
            .map_err(blame_tools)
    }

    /// The constraint for a `response_format` reply: a JSON value matching `schema`, or — when
    /// `tools` are offered and callable — one or more Hermes `<tool_call>` blocks instead, each
    /// body constrained like a forced call's. The JSON is the whole reply, so the prompt must be
    /// rendered with thinking off. Shares the forced calls' environment, under the same
    /// once-per-model contract for `tokenizer`, `vocab` and `eos_ids`. A schema llguidance
    /// cannot compile fails with [`GrammarRejected`], blaming the tools when one of their schemas
    /// is the one at fault.
    pub fn response_constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        schema: &Value,
        tools: Option<&Value>,
    ) -> Result<Constraint> {
        let env = self.env(tokenizer, vocab, eos_ids)?;
        let reply = with_json_options(&caps::cap_numbers(schema)?);
        // The shape check again, on exactly what llguidance will compile.
        shape::check_shape(&reply)?;
        let Some(tools) = tools else {
            return env.constraint(TopLevelGrammar::from_json_schema(reply));
        };
        let call = call_schema(tools)?;
        let grammar = response_format_grammar(
            &reply,
            &call,
            &env.marker("<tool_call>"),
            &env.marker("</tool_call>"),
        )?;
        env.constraint(grammar).map_err(|e| {
            // The combined grammar does not say which half failed: the call schema compiled on
            // its own does, and it is only compiled again on this failure path.
            match env.constraint(TopLevelGrammar::from_json_schema(call)) {
                Err(tools_err) => blame_tools(tools_err),
                Ok(_) => e,
            }
        })
    }

    /// The shared environment, built by the first request that needs one.
    fn env(&self, tokenizer: &Tokenizer, vocab: usize, eos_ids: &[u32]) -> Result<&ConstraintEnv> {
        self.env
            .get_or_init(|| {
                ConstraintEnv::new(tokenizer, vocab, eos_ids).map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }
}

/// Whether a request's `tool_choice` forces a tool call over its `tools` — [`ToolChoice::Required`]
/// or [`ToolChoice::Function`], with `tools` present — so its reply needs a grammar. The decision
/// [`ToolConstrainer::constraint`] makes, without building anything.
pub fn forces_tool_call(tools: Option<&Value>, tool_choice: Option<&ToolChoice>) -> bool {
    tools.is_some()
        && matches!(
            tool_choice,
            Some(ToolChoice::Required | ToolChoice::Function(_))
        )
}

/// The grammar a `tool_choice` forces over `tools`: [`ToolChoice::Required`] (any tool) or
/// [`ToolChoice::Function`] (that one), `None` for [`ToolChoice::Auto`]/[`ToolChoice::None`]/absent.
fn forced_tool_grammar(
    tools: Option<&Value>,
    tool_choice: Option<&ToolChoice>,
) -> Result<Option<TopLevelGrammar>> {
    let Some(tools) = tools.filter(|_| forces_tool_call(tools, tool_choice)) else {
        return Ok(None);
    };
    let only = match tool_choice {
        Some(ToolChoice::Function(name)) => Some(name.as_str()),
        _ => None,
    };
    let filtered;
    let tools = if let Some(name) = only {
        let arr = tools.as_array().cloned().unwrap_or_default();
        filtered = Value::Array(
            arr.into_iter()
                .filter(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        == Some(name)
                })
                .collect(),
        );
        &filtered
    } else {
        tools
    };
    forced_tool_call_grammar(tools).map(Some)
}

/// Build a JSON-schema grammar constraining the tool-call BODY — a single JSON object
/// `{"name": <one-of-the-tool-names>, "arguments": <that tool's parameter schema>}` (the union over
/// the request's tools). The caller prefills the `<tool_call>` opener and constrains only this
/// body, so the grammar stays pure JSON over normal byte tokens (no special-token / byte-grammar
/// mismatch). Used for `tool_choice: "required"` / a named tool — the model MUST emit one valid,
/// schema-conforming call. `tools` is the OpenAI `tools` array.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn forced_tool_call_grammar(tools: &Value) -> Result<TopLevelGrammar> {
    Ok(TopLevelGrammar::from_json_schema(call_schema(tools)?))
}

/// The call-body schema over `tools` as llguidance compiles it — [`tool_call_schema`] with the
/// JSON options — after the shape check has passed on exactly that JSON (a refusal blames the
/// tools).
fn call_schema(tools: &Value) -> Result<Value> {
    let call = with_json_options(&tool_call_schema(tools)?);
    shape::check_shape(&call).map_err(|r| GrammarRejected::tools(r.message))?;
    Ok(call)
}

/// The JSON schema of one tool-call body over `tools`: `{"name": .., "arguments": ..}`, one
/// `anyOf` alternative per tool.
fn tool_call_schema(tools: &Value) -> Result<Value> {
    let arr = tools
        .as_array()
        .ok_or_else(|| GrammarRejected::tools("`tools` is not an array"))?;
    // One JSON-schema alternative per tool: { name: const, arguments: <params> }.
    let mut alts: Vec<Value> = Vec::new();
    for (i, t) in arr.iter().enumerate() {
        let f = t
            .get("function")
            .ok_or_else(|| GrammarRejected::tools("a tool has no `function`"))?;
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| GrammarRejected::tools("a tool has no string `function.name`"))?;
        let mut params = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object"}));
        // Refused here, for the forced path as for `response_format`: a schema llguidance would
        // miscompile or not survive compiling (see `caps::check_schema`). Checked as the client
        // wrote it, its references relative to the parameters themselves…
        caps::check_schema(&params).map_err(|r| GrammarRejected::tools(r.message))?;
        // …which is how a tool's `#/$defs/…` means them, so they are moved to where the
        // parameters sit in this schema.
        shape::relocate_refs(&mut params, &format!("/anyOf/{i}/properties/arguments"));
        // A `$schema` there passed the check, so it names a dialect the shape check accepts, its
        // rules applied; below the root of this schema it would be refused. It is dropped, and
        // the tool compiled as 2020-12 means what it meant: see `shape::drop_dialect`.
        shape::drop_dialect(&mut params);
        alts.push(serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "const": name },
                "arguments": params,
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        }));
    }
    Ok(serde_json::json!({ "anyOf": alts }))
}

/// The whitespace a JSON value under one of these grammars may put between two of its tokens: a
/// run of at most this many characters, as llama.cpp's JSON grammars bound it. llguidance's default
/// allows any run, and a small model under the grammar will drift into one — tabs until the budget
/// runs out.
const JSON_WHITESPACE: &str = r"[\x20\x0A\x0D\x09]{1,20}";

/// `schema` with the llguidance JSON options every grammar here compiles with: whitespace bounded
/// to [`JSON_WHITESPACE`], and `oneOf` read as `anyOf`, as llama.cpp's `json-schema-to-grammar`
/// reads it — exclusivity is a property a generating grammar cannot check, and llguidance refuses
/// a `oneOf` whose branches it cannot prove disjoint. A schema that sets its own options
/// (`x-guidance`) keeps them.
fn with_json_options(schema: &Value) -> Value {
    let mut schema = schema.clone();
    if let Some(obj) = schema.as_object_mut() {
        obj.entry("x-guidance").or_insert_with(
            || serde_json::json!({ "whitespace_pattern": JSON_WHITESPACE, "coerce_one_of": true }),
        );
    }
    schema
}

/// The grammar for a `response_format` reply that may also be tool calls: one JSON value matching
/// `reply`, or — `tools` offered, and callable (`tool_choice` `"auto"` or absent), as OpenAI
/// allows — one or more Hermes `<tool_call>` blocks, the dialect the forced tool path primes, each
/// body matching `call`. The choice is the model's; the grammar only guarantees that whichever it
/// makes is well formed. `open` and `close` are the block markers already spelled for lark (see
/// [`ConstraintEnv::marker`]).
///
/// The JSON is the WHOLE reply — no reasoning block, no code fence — so the caller must render
/// the prompt with thinking off: a thinking model's `<think>` markers are its own special tokens,
/// and a grammar that let the model reason first would have to know each template's markers.
fn response_format_grammar(
    reply: &Value,
    call: &Value,
    open: &str,
    close: &str,
) -> Result<TopLevelGrammar> {
    // `%json` takes the schema as JSON text, so serialising it is the whole embedding. The
    // whitespace between call blocks, and after the last one, is bounded like the JSON's own.
    let lark = format!(
        "start: reply | calls\n\
         reply: %json {reply}\n\
         calls: call (WS? call)* WS?\n\
         call: {open} WS? %json {call} WS? {close}\n\
         WS: /{ws}/\n",
        ws = JSON_WHITESPACE,
        reply = serde_json::to_string(reply)?,
        call = serde_json::to_string(call)?,
    );
    Ok(TopLevelGrammar::from_lark(lark))
}
