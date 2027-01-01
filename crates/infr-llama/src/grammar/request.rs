//! The grammar a request asks for: forced tool calls ([`ToolConstrainer`]) and
//! `response_format` replies.

use super::harmony::HarmonyCalls;
use super::{Constraint, ConstraintEnv, GrammarRejected, JSON_WHITESPACE};
use anyhow::{Result, anyhow};
use infr_chat::{GrammarSyntax, Marker, MarkerIds, OutputFormat, ToolChoice};
use mskr::{Grammar, JsonValue, Limits, validate_schema};
use serde_json::Value;
use std::fmt::Write;
use tknz::Tokenizer;

/// `e` blamed on the request's `tools` when it is a [`GrammarRejected`]; any other error as is.
fn blame_tools(e: anyhow::Error) -> anyhow::Error {
    match e.downcast::<GrammarRejected>() {
        Ok(r) => GrammarRejected::tools(r.message),
        Err(e) => e,
    }
}

/// Validate a JSON Schema `Value` against `mskr`'s iterative dialect, keyword, `$ref`, and depth
/// validator before embedding or relocating its references.
pub(super) fn validate_tool_schema(schema: &Value) -> Result<()> {
    let raw = serde_json::to_string(schema)?;
    let limits = Limits::new();
    let parsed =
        JsonValue::parse(&raw, limits).map_err(|e| GrammarRejected::tools(e.to_string()))?;
    validate_schema(&parsed, limits).map_err(|e| GrammarRejected::tools(e.to_string()))?;
    Ok(())
}

/// Remove the root `$schema` of a schema that passed [`validate_tool_schema`], so it can sit
/// below the root of another document compiled as 2020-12.
pub(super) fn drop_dialect(schema: &mut Value) {
    if let Value::Object(obj) = schema {
        obj.remove("$schema");
    }
}

/// Keywords whose value is one subschema (`items` also a list of them, in older drafts).
const SCHEMA_ONE: [&str; 12] = [
    "additionalProperties",
    "additionalItems",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
];
/// Keywords whose value is a list of subschemas.
const SCHEMA_LIST: [&str; 4] = ["allOf", "anyOf", "oneOf", "prefixItems"];
/// Keywords whose value maps names to subschemas — the keys are names, not keywords.
const SCHEMA_MAP: [&str; 6] = [
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
    "patternProperties",
    "properties",
];

/// Move every local `$ref` at a schema position of `schema` from its own root to `at`, the JSON
/// pointer where `schema` sits inside the document `mskr` compiles — so a tool's `#/$defs/…`
/// still names the tool's own definitions once its parameters are placed inside the call schema.
/// A `$ref` in data (a `const`, a `default`…) is data, and kept as it is.
pub(super) fn relocate_refs(schema: &mut Value, at: &str) {
    let mut stack = vec![schema];
    while let Some(v) = stack.pop() {
        let Value::Object(obj) = v else { continue };
        if let Some(Value::String(r)) = obj.get_mut("$ref")
            && let Some(rest) = r.strip_prefix('#')
        {
            *r = format!("#{at}{rest}");
        }
        for (k, child) in obj.iter_mut() {
            let k = k.as_str();
            let one = SCHEMA_ONE.contains(&k);
            if (one && !child.is_array()) || (one && k != "items") {
                stack.push(child);
            } else if one || SCHEMA_LIST.contains(&k) {
                if let Value::Array(items) = child {
                    stack.extend(items.iter_mut());
                }
            } else if SCHEMA_MAP.contains(&k)
                && let Value::Object(m) = child
            {
                stack.extend(m.values_mut());
            }
        }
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
                Grammar::lark(format!("start: call\n{}", calls.rules))
            }
            OutputFormat::Harmony => {
                let calls = HarmonyCalls::new(&tools, tokenizer)?;
                Grammar::lark(format!("start: call\n{}", calls.rules))
            }
            // An action block is an array of objects between its markers: no grammar for it
            // yet.
            OutputFormat::Cohere2Moe => return Err(no_cohere_grammar()),
        };
        self.env(tokenizer, vocab, eos_ids)?
            .constraint(grammar)
            .map(Some)
            .map_err(blame_tools)
    }

    /// The constraint for a `response_format` reply: a JSON value matching `schema`, or — when
    /// `tools` are offered and callable — calls instead, in the model's format (Hermes
    /// `<tool_call>` blocks, Mistral's marked calls, or one harmony call), each constrained like a
    /// forced call's. A Cohere2MoE reply is refused either way: the format has no grammar yet.
    /// When `single_tool_call` is true, at most one call is admitted; otherwise
    /// one or more (harmony always admits one at most). The JSON is the whole reply, so the prompt
    /// must be rendered with thinking off. Shares the forced calls' environment, under the same
    /// once-per-model contract for `tokenizer`, `vocab` and `eos_ids`. A schema `mskr` cannot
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
        // The reply's whole grammar is the format's own, tools or not: refused before the
        // schema or the environment is read.
        if self.format == OutputFormat::Cohere2Moe {
            return Err(no_cohere_grammar());
        }
        let env = self.env(tokenizer, vocab, eos_ids)?;
        let reply_str = serde_json::to_string(schema)?;
        let Some(tools) = tools else {
            return env.constraint(Grammar::json_schema(reply_str));
        };
        // With the combined grammar, the calls alone as it has them.
        let (grammar, calls_alone) = match self.format {
            OutputFormat::Tagged => {
                let call = call_schema(tools)?;
                let call_str = serde_json::to_string(&call)?;
                let grammar = response_format_grammar(
                    &reply_str,
                    &call_str,
                    &env.marker("<tool_call>"),
                    &env.marker("</tool_call>"),
                    single_tool_call,
                );
                (grammar, Grammar::json_schema(call_str))
            }
            OutputFormat::Mistral { call_id } => {
                let MistralCalls { open, rules } = MistralCalls::new(tools, tokenizer, call_id)?;
                // Each call opens with its marker's token, the first included.
                let calls = if single_tool_call {
                    format!("{open} call")
                } else {
                    format!("({open} call)+")
                };
                let grammar = Grammar::lark(format!(
                    "start: reply | calls\nreply: %json {reply_str}\ncalls: {calls}\n{rules}",
                ));
                let alone = format!("start: {open} call\n{rules}");
                (grammar, Grammar::lark(alone))
            }
            // One call at most: `<|call|>` ends the reply.
            OutputFormat::Harmony => {
                let HarmonyCalls {
                    channel,
                    message,
                    rules,
                } = HarmonyCalls::new(tools, tokenizer)?;
                let open = format!("{channel} \"commentary to=functions.\"");
                let grammar = Grammar::lark(format!(
                    "start: reply | calls\n\
                     reply: {channel} \"final\" {message} %json {reply_str}\n\
                     calls: {open} call\n{rules}",
                ));
                let alone = format!("start: {open} call\n{rules}");
                (grammar, Grammar::lark(alone))
            }
            // Already refused above, before the schema was read; here for the match's
            // exhaustiveness.
            OutputFormat::Cohere2Moe => return Err(no_cohere_grammar()),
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

/// The refusal [`ToolConstrainer`] answers for a Cohere2MoE request that needs a tool-call
/// grammar: this build has none for the format, so nothing is constrained to another format's
/// shape. A caller blames the field it asked with (`tool_choice` or `response_format`), not the
/// request's `tools`.
fn no_cohere_grammar() -> anyhow::Error {
    GrammarRejected::format("the Cohere2MoE format has no tool-call grammar")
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

/// Build an `mskr` [`Grammar`] for a Responses API `custom` tool grammar (`lark` or `regex`).
///
/// # Errors
///
/// Empty definitions or invalid regex trailing escapes fail with [`GrammarRejected`] blamed on
/// `tools`.
pub fn custom_tool_grammar(syntax: GrammarSyntax, definition: &str) -> Result<Grammar> {
    if definition.is_empty() {
        return Err(GrammarRejected::tools(
            "a custom tool's grammar `definition` must be a non-empty string",
        ));
    }
    match syntax {
        GrammarSyntax::Lark => Ok(Grammar::lark(definition)),
        GrammarSyntax::Regex => {
            if has_trailing_unescaped_backslash(definition) {
                return Err(GrammarRejected::tools(
                    "invalid regex grammar: trailing unescaped backslash",
                ));
            }
            Ok(Grammar::regex(definition))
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
            drop_dialect(&mut params);
            validate_tool_schema(&params)?;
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
pub fn forced_tool_call_grammar(tools: &Value) -> Result<Grammar> {
    let schema = call_schema(tools)?;
    Ok(Grammar::json_schema(serde_json::to_string(&schema)?))
}

/// The call-body schema over `tools` as `mskr` compiles it, validated via [`validate_tool_schema`].
pub(super) fn call_schema(tools: &Value) -> Result<Value> {
    let call = tool_call_schema(tools)?;
    validate_tool_schema(&call)?;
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
        // Validate as the client wrote it, with its own dialect and root-relative references…
        validate_tool_schema(&params)?;
        // …then relocate local `#/...` references to where `arguments` sits in this call schema.
        relocate_refs(&mut params, &format!("/anyOf/{i}/properties/arguments"));
        // Drop the root `$schema` once validated so it can sit below the root of the 2020-12
        // call schema.
        drop_dialect(&mut params);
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
    reply: &str,
    call: &str,
    open: &str,
    close: &str,
    single_tool_call: bool,
) -> Grammar {
    // `%json` takes the schema as JSON text. When `single_tool_call` is true, one call closes the
    // reply with no trailing whitespace so generation stops at `</tool_call>`; otherwise
    // whitespace between call blocks, and after the last one, is bounded like the JSON's own.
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
    );
    Grammar::lark(lark)
}

#[cfg(test)]
mod ref_tests {
    use super::*;

    /// The relocation rewrites references at schema positions only: a `$ref` in a constant keeps
    /// its value.
    #[test]
    fn relocation_leaves_data_alone() {
        let mut s = serde_json::json!({"properties": {
            "a": {"$ref": "#/$defs/A"},
            "c": {"const": {"$ref": "#"}},
            "d": {"default": {"$ref": "#"}}
        }, "$defs": {"A": {"items": {"$ref": "#"}}}});
        relocate_refs(&mut s, "/x");
        assert_eq!(s["properties"]["a"]["$ref"], "#/x/$defs/A");
        assert_eq!(s["$defs"]["A"]["items"]["$ref"], "#/x");
        assert_eq!(s["properties"]["c"]["const"]["$ref"], "#");
        assert_eq!(s["properties"]["d"]["default"]["$ref"], "#");
    }
}

#[cfg(test)]
#[path = "mistral_tests.rs"]
mod mistral_tests;

#[cfg(test)]
#[path = "cohere_tests.rs"]
mod cohere_tests;
