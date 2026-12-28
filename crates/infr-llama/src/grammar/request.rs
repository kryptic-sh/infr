//! The grammar a request asks for: forced tool calls ([`ToolConstrainer`]) and
//! `response_format` replies.

use super::harmony::HarmonyCalls;
use super::{Constraint, ConstraintEnv, GrammarRejected, caps, shape};
use anyhow::{Result, anyhow};
use infr_chat::{GrammarSyntax, Marker, MarkerIds, OutputFormat, ToolChoice};
use llguidance::api::TopLevelGrammar;
use serde_json::Value;
use std::fmt::Write;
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
    format: OutputFormat,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ToolConstrainer {
    /// A constrainer for a model that writes its calls in `format`; the default is for
    /// [`OutputFormat::Tagged`].
    pub fn for_format(format: OutputFormat) -> Self {
        Self {
            format,
            ..Self::default()
        }
    }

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
        let Some(tools) = forced_tools(tools, tool_choice) else {
            return Ok(None);
        };
        let grammar = match self.format {
            OutputFormat::Tagged => forced_tool_call_grammar(&tools)?,
            OutputFormat::Mistral { call_id } => {
                let calls = MistralCalls::new(&tools, tokenizer, call_id)?;
                TopLevelGrammar::from_lark(format!("start: call\n{}", calls.rules))
            }
            OutputFormat::Harmony => {
                let calls = HarmonyCalls::new(&tools, tokenizer)?;
                TopLevelGrammar::from_lark(format!("start: call\n{}", calls.rules))
            }
        };
        self.env(tokenizer, vocab, eos_ids)?
            .constraint(grammar)
            .map(Some)
            .map_err(blame_tools)
    }

    /// The constraint for a `response_format` reply: a JSON value matching `schema`, or — when
    /// `tools` are offered and callable — calls instead, in the model's format (Hermes
    /// `<tool_call>` blocks, Mistral's marked calls, or one harmony call), each constrained like a
    /// forced call's. When `single_tool_call` is true, at most one call is admitted; otherwise
    /// one or more (harmony always admits one at most). The JSON is the whole reply, so the prompt
    /// must be rendered with thinking off. Shares the forced calls' environment, under the same
    /// once-per-model contract for `tokenizer`, `vocab` and `eos_ids`. A schema llguidance cannot
    /// compile fails with [`GrammarRejected`], blaming the tools when one of their schemas is the
    /// one at fault.
    pub fn response_constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        schema: &Value,
        tools: Option<&Value>,
        single_tool_call: bool,
    ) -> Result<Constraint> {
        let env = self.env(tokenizer, vocab, eos_ids)?;
        let reply = with_json_options(&caps::cap_numbers(schema)?);
        // The shape check again, on exactly what llguidance will compile.
        shape::check_shape(&reply)?;
        let Some(tools) = tools else {
            return env.constraint(TopLevelGrammar::from_json_schema(reply));
        };
        // With the combined grammar, the calls alone as it has them.
        let (grammar, calls_alone) = match self.format {
            OutputFormat::Tagged => {
                let call = call_schema(tools)?;
                let grammar = response_format_grammar(
                    &reply,
                    &call,
                    &env.marker("<tool_call>"),
                    &env.marker("</tool_call>"),
                    single_tool_call,
                )?;
                (grammar, TopLevelGrammar::from_json_schema(call))
            }
            OutputFormat::Mistral { call_id } => {
                let MistralCalls { open, rules } = MistralCalls::new(tools, tokenizer, call_id)?;
                // Each call opens with its marker's token, the first included.
                let calls = if single_tool_call {
                    format!("{open} call")
                } else {
                    format!("({open} call)+")
                };
                let grammar = TopLevelGrammar::from_lark(format!(
                    "start: reply | calls\nreply: %json {reply}\ncalls: {calls}\n{rules}",
                    reply = serde_json::to_string(&reply)?,
                ));
                let alone = format!("start: {open} call\n{rules}");
                (grammar, TopLevelGrammar::from_lark(alone))
            }
            // One call at most: `<|call|>` ends the reply.
            OutputFormat::Harmony => {
                let HarmonyCalls {
                    channel,
                    message,
                    rules,
                } = HarmonyCalls::new(tools, tokenizer)?;
                let open = format!("{channel} \"commentary to=functions.\"");
                let grammar = TopLevelGrammar::from_lark(format!(
                    "start: reply | calls\n\
                     reply: {channel} \"final\" {message} %json {reply}\n\
                     calls: {open} call\n{rules}",
                    reply = serde_json::to_string(&reply)?,
                ));
                let alone = format!("start: {open} call\n{rules}");
                (grammar, TopLevelGrammar::from_lark(alone))
            }
        };
        env.constraint(grammar).map_err(|e| {
            // The combined grammar does not say which half failed: the calls compiled on their
            // own do, and they are only compiled again on this failure path.
            match env.constraint(calls_alone) {
                Err(tools_err) => blame_tools(tools_err),
                Ok(_) => e,
            }
        })
    }

    /// Build a [`Constraint`] for a Responses API `custom` tool's grammar (`lark` or `regex`).
    /// Rejections blame `tools`.
    pub fn custom_constraint(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        syntax: GrammarSyntax,
        definition: &str,
    ) -> Result<Constraint> {
        let grammar = custom_tool_grammar(syntax, definition)?;
        self.env(tokenizer, vocab, eos_ids)?
            .constraint(grammar)
            .map_err(blame_tools)
    }

    /// Validate that a Responses API `custom` tool's grammar compiles against this model's
    /// tokenizer.
    pub fn validate_custom_grammar(
        &self,
        tokenizer: &Tokenizer,
        vocab: usize,
        eos_ids: &[u32],
        syntax: GrammarSyntax,
        definition: &str,
    ) -> Result<()> {
        self.custom_constraint(tokenizer, vocab, eos_ids, syntax, definition)
            .map(drop)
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

/// Whether a request's `tool_choice` forces a tool call over its `tools` — [`ToolChoice::Required`],
/// [`ToolChoice::Function`], or [`ToolChoice::Custom`], with `tools` present — so its reply needs
/// a constraint or forced path. The decision [`ToolConstrainer::constraint`] makes, without
/// building anything.
pub fn forces_tool_call(tools: Option<&Value>, tool_choice: Option<&ToolChoice>) -> bool {
    tools.is_some()
        && matches!(
            tool_choice,
            Some(ToolChoice::Required | ToolChoice::Function(_) | ToolChoice::Custom(_))
        )
}

/// The `tools` a `tool_choice` forces a call to: all of them ([`ToolChoice::Required`]) or the
/// named one ([`ToolChoice::Function`] / [`ToolChoice::Custom`]); `None` for
/// [`ToolChoice::Auto`]/[`ToolChoice::None`]/absent.
fn forced_tools(tools: Option<&Value>, tool_choice: Option<&ToolChoice>) -> Option<Value> {
    let tools = tools.filter(|_| forces_tool_call(tools, tool_choice))?;
    let name = match tool_choice {
        Some(ToolChoice::Function(name) | ToolChoice::Custom(name)) => name.as_str(),
        _ => return Some(tools.clone()),
    };
    let arr = tools.as_array().cloned().unwrap_or_default();
    Some(Value::Array(
        arr.into_iter()
            .filter(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    == Some(name)
            })
            .collect(),
    ))
}

fn has_trailing_unescaped_backslash(pattern: &str) -> bool {
    pattern.chars().rev().take_while(|&c| c == '\\').count() % 2 == 1
}

/// Build a [`TopLevelGrammar`] for a Responses API `custom` tool grammar (`lark` or `regex`).
///
/// # Errors
///
/// Empty definitions or invalid regex trailing escapes fail with [`GrammarRejected`] blamed on
/// `tools`.
pub fn custom_tool_grammar(syntax: GrammarSyntax, definition: &str) -> Result<TopLevelGrammar> {
    if definition.is_empty() {
        return Err(GrammarRejected::tools(
            "a custom tool's grammar `definition` must be a non-empty string",
        ));
    }
    match syntax {
        GrammarSyntax::Lark => Ok(TopLevelGrammar::from_lark(definition.to_owned())),
        GrammarSyntax::Regex => {
            if has_trailing_unescaped_backslash(definition) {
                return Err(GrammarRejected::tools(
                    "invalid regex grammar: trailing unescaped backslash",
                ));
            }
            Ok(TopLevelGrammar::from_regex(definition))
        }
    }
}

/// Mistral's calls as lark: the rule `call`, what follows a `[TOOL_CALLS]` token (`open`): a tool's
/// name, its `[CALL_ID]` when the template writes one, `[ARGS]` and the arguments. The markers are
/// control tokens, which no byte literal matches, so they are named by id.
struct MistralCalls {
    open: String,
    rules: String,
}

impl MistralCalls {
    fn new(tools: &Value, tokenizer: &Tokenizer, call_id: bool) -> Result<Self> {
        // The same refusals and size bounds as every other call grammar, over all the tools.
        call_schema(tools)?;
        let ids = MarkerIds::of(tokenizer);
        let token = |marker: Marker| {
            ids.as_ref()
                .and_then(|ids| ids.id(marker))
                .map(|id| format!("<[{id}]>"))
                .ok_or_else(|| anyhow!("the vocabulary has no {} token", marker.token_text()))
        };
        let args = token(Marker::Args)?;
        let id = if call_id {
            format!("{} CALL_ID ", token(Marker::CallId)?)
        } else {
            String::new()
        };
        let mut names = Vec::new();
        let mut rules = String::new();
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
            shape::drop_dialect(&mut params);
            let params = with_json_options(&params);
            shape::check_shape(&params).map_err(|r| GrammarRejected::tools(r.message))?;
            names.push(format!("call{i}"));
            // Writing into a `String` cannot fail.
            let _ = writeln!(
                rules,
                "call{i}: {name} {id}{args} %json {params}",
                name = serde_json::to_string(name)?,
                params = serde_json::to_string(&params)?,
            );
        }
        if names.is_empty() {
            return Err(GrammarRejected::tools("`tools` has no tool to call"));
        }
        let _ = writeln!(rules, "call: {}", names.join(" | "));
        if call_id {
            rules.push_str("CALL_ID: /[a-zA-Z0-9]{9}/\n");
        }
        Ok(Self {
            open: token(Marker::ToolCalls)?,
            rules,
        })
    }
}

/// `parameters` as a schema of an object, which a marked call's arguments are: a schema that
/// names no type is given one, and one that rules objects out is refused. Absent or empty
/// parameters are any object, as llama.cpp's `common_chat_tool_parameters` has it. Giving an
/// untyped schema the type goes further than llama.cpp, which passes it on as it is, and narrows
/// what the client declared.
pub(super) fn object_schema(parameters: Option<&Value>) -> Result<Value> {
    let mut schema = match parameters {
        None | Some(Value::Null | Value::Bool(true)) => serde_json::json!({}),
        Some(schema) => schema.clone(),
    };
    let allowed = match schema.as_object_mut() {
        Some(obj) => match obj.get("type") {
            None => true,
            Some(Value::String(t)) => t == "object",
            Some(Value::Array(types)) => types.iter().any(|t| t == "object"),
            Some(_) => false,
        },
        None => false,
    };
    if !allowed {
        return Err(GrammarRejected::tools(
            "a tool's `parameters` admit no object, which a call's arguments are",
        ));
    }
    schema["type"] = "object".into();
    Ok(schema)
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
pub(super) fn call_schema(tools: &Value) -> Result<Value> {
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
pub(super) fn with_json_options(schema: &Value) -> Value {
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
/// allows — Hermes `<tool_call>` blocks (at most one when `single_tool_call` is true, else one or
/// more), the dialect the forced tool path primes, each body matching `call`. The choice is the
/// model's; the grammar only guarantees that whichever it makes is well formed. `open` and
/// `close` are the block markers already spelled for lark (see [`ConstraintEnv::marker`]).
///
/// The JSON is the WHOLE reply — no reasoning block, no code fence — so the caller must render
/// the prompt with thinking off: a thinking model's `<think>` markers are its own special tokens,
/// and a grammar that let the model reason first would have to know each template's markers.
fn response_format_grammar(
    reply: &Value,
    call: &Value,
    open: &str,
    close: &str,
    single_tool_call: bool,
) -> Result<TopLevelGrammar> {
    // `%json` takes the schema as JSON text, so serialising it is the whole embedding. When
    // `single_tool_call` is true, one call closes the reply with no trailing whitespace so
    // generation stops at `</tool_call>`; otherwise whitespace between call blocks, and after the
    // last one, is bounded like the JSON's own.
    let calls = if single_tool_call {
        "call"
    } else {
        "call (WS? call)* WS?"
    };
    let lark = format!(
        "start: reply | calls\n\
         reply: %json {reply}\n\
         calls: {calls}\n\
         call: {open} WS? %json {call} WS? {close}\n\
         WS: /{ws}/\n",
        ws = JSON_WHITESPACE,
        reply = serde_json::to_string(reply)?,
        call = serde_json::to_string(call)?,
    );
    Ok(TopLevelGrammar::from_lark(lark))
}

#[cfg(test)]
#[path = "mistral_tests.rs"]
mod mistral_tests;
