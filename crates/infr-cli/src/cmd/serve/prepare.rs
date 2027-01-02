//! A chat request turned into its prompt and the plan of its reply.

use super::generator::GenBackend;
use super::thinking;

/// Tool-call parsing is enabled only when the request offers at least one tool and has not
/// explicitly disabled calls with `tool_choice: "none"`.
pub(super) fn tool_parsing_allowed(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
) -> bool {
    tools
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && !matches!(tool_choice, Some(infr_chat::ToolChoice::None))
}

/// How one request's reply is generated, decided from the request before anything runs.
pub(super) enum Plan {
    /// A forced `tool_choice`: the prompt is primed with the format's call opener and the call body
    /// is grammar-constrained. Wins over `response_format` — the reply is a call, not content.
    ForcedTool(infr_llama::grammar::Constraint),
    /// A forced Responses API `custom` tool (`tool_choice: {"type": "custom", "name": ..}` or
    /// `"required"` with a single custom tool): raw `input` is generated directly (grammar-
    /// constrained when `format.type == "grammar"`, unconstrained when `format.type == "text"`).
    ForcedCustom {
        name: String,
        constraint: Option<infr_llama::grammar::Constraint>,
    },
    /// `response_format`: the whole reply is grammar-constrained JSON — or tool calls, when `tools`
    /// are offered and callable (`calls`, their declared schemas), as OpenAI allows under
    /// `tool_choice: "auto"`.
    Json {
        constraint: infr_llama::grammar::Constraint,
        calls: Option<infr_chat::ToolSchemas>,
    },
    /// Free text through the reasoning/content/tool-call splitter, parsing tool calls against
    /// `tools`, the declared schemas, when tools are offered and callable (`None` otherwise).
    Free {
        tools: Option<infr_chat::ToolSchemas>,
        /// The prompt was rendered with reasoning on: the splitter reads a `<think>` as such.
        thinking: bool,
    },
}

/// A request ready to generate: its prompt, optionally pre-tokenized once by
/// [`prepare_for_server`], and how its reply is generated. Built once per request — by
/// [`prepare_for_server`] before the request queues, or by [`run_chat`](super::reply::run_chat)
/// for a caller that did not prepare — and consumed by [`run_prepared`](super::reply::run_prepared).
pub(super) struct Prepared {
    pub(super) prompt: String,
    pub(super) tokens: Option<Vec<u32>>,
    pub(super) plan: Plan,
    /// How the model writes its tool calls, for reading the reply.
    pub(super) call_format: infr_chat::OutputFormat,
    /// The request's declared tools, callable or not: a forced call's name is read against them,
    /// and their names say how long a reply's call header may be.
    pub(super) declared: infr_chat::ToolSchemas,
    /// The request fields left out of the prompt, which the model cannot follow.
    pub(super) ignored_fields: Vec<&'static str>,
}

/// Refuse a chat or completion request to a model that cannot generate text: the request's
/// fault (a `400`), not the server's failure it would be once the runner refused it.
pub(super) fn refuse_embedding_only(be: &dyn GenBackend) -> anyhow::Result<()> {
    if be.generates() {
        return Ok(());
    }
    Err(infr_server::ParamError {
        param: "model",
        message: crate::chat_model::EMBEDDING_ONLY_REFUSAL.into(),
    }
    .into())
}

/// Render the request's prompt and build the constraint it needs.
///
/// A request the backend cannot constrain, or whose schema the grammar engine rejects, fails with a
/// [`infr_server::ParamError`] — a `400` naming the field at fault — never an unconstrained reply.
///
/// `response_format` renders with thinking OFF: its grammar constrains the whole reply to JSON, and
/// the reasoning markers are the model's own special tokens, which that grammar does not model. A
/// forced `tool_choice` renders the same way, because its prompt ends in the format's call opener
/// ([`infr_chat::OutputFormat::call_primer`]): with thinking on, a template that prefills `<think>`
/// would leave the call inside an unclosed reasoning block. Both arms therefore drop reasoning.
/// llama.cpp's server instead lets the model reason first and constrains only what follows, through
/// a per-template reasoning parser this crate does not have; reason-first was not taken here.
pub(super) fn prepare(
    be: &dyn GenBackend,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> anyhow::Result<Prepared> {
    refuse_embedding_only(be)?;
    let need_constraint = |param: &'static str| -> anyhow::Result<()> {
        if be.can_constrain() {
            return Ok(());
        }
        Err(infr_server::ParamError {
            param,
            message: format!(
                "{param} needs grammar-constrained generation, which this model's backend does \
                 not support"
            ),
        }
        .into())
    };
    let call_format = be.renderer().output_format();
    // What the prompt lists. Every other use of `tools` is of all the reply may call.
    let listed = params.prompt_tools(tools);
    let listed = listed.as_deref();
    let declared = || {
        tools.map_or_else(
            infr_chat::ToolSchemas::default,
            infr_chat::ToolSchemas::from_tools,
        )
    };
    let forced = infr_llama::grammar::forces_tool_call(tools, tool_choice);
    // Folded here, once, so that every render below is of the same history. A render's split of a
    // message's calls (harmony's) comes after: it stops collecting results at a system message.
    let folded;
    let messages = if messages
        .iter()
        .skip(1)
        .any(|m| infr_chat::is_system_role(&m.role))
    {
        if be.renderer().takes_later_system() == Some(false) {
            // Text after tool results is one turn with them on the Messages API alone.
            let after_tool = if params.messages_api {
                infr_chat::UserTurnAfterToolNote::JoinsToolResult
            } else {
                infr_chat::UserTurnAfterToolNote::StaysApart
            };
            // A template that renders no tool result would lose a note folded into one.
            let renders_tool_result = be.renderer().renders_tool_result() != Some(false);
            folded = infr_chat::fold_system_messages(messages, after_tool, renders_tool_result);
            &folded[..]
        } else if be.renderer().renders_tool_result() == Some(true)
            && be.renderer().renders_tool_result_across_system() == Some(false)
        {
            // The template takes later system messages where they stand, yet drops a tool
            // result that one parts from its call: fold only the systems inside that exchange.
            folded = infr_chat::fold_system_messages_in_tool_exchanges(messages);
            &folded[..]
        } else {
            messages
        }
    } else {
        messages
    };
    // What the request asks of the reasoning is checked whatever the reply is held to, though
    // only a free reply reasons.
    let thinking::Resolved {
        mut thinking,
        mut ignored_fields,
    } = match params.thinking {
        Some(ask) => {
            let free = !forced && params.response_format.is_none();
            let beside = params.thinking_beside_effort;
            thinking::resolve(be.renderer(), ask, free, params.messages_api, beside)?
        }
        None => thinking::Resolved::default(),
    };
    // Each constraint is checked for first and compiled second: a backend that cannot apply one
    // is refused before any grammar is built for it.
    let forced_custom = forced_custom_tool(tools, tool_choice, &params.custom_tools)?;
    let custom_needs_constraint = match forced_custom {
        Some(c) => matches!(c.format, infr_chat::CustomToolFormat::Grammar { .. }),
        None => forced,
    };
    if custom_needs_constraint {
        need_constraint("tool_choice")?;
    }
    if let Some(custom) = forced_custom {
        // Validate any other custom tool grammars on the request too, then build this tool's.
        let mut constraint = None;
        for other in &params.custom_tools {
            if let infr_chat::CustomToolFormat::Grammar { syntax, definition } = &other.format {
                if other.name == custom.name {
                    constraint = Some(
                        be.renderer()
                            .custom_tool_constraint(*syntax, definition)
                            .map_err(|e| grammar_rejected(e, "tools"))?,
                    );
                } else {
                    be.renderer()
                        .validate_custom_grammar(*syntax, definition)
                        .map_err(|e| grammar_rejected(e, "tools"))?;
                }
            }
        }
        if constraint.is_some() {
            refuse_logprobs_with(params, "tool_choice")?;
        }
        let prompt = be
            .renderer()
            .render_no_think(messages, listed)
            .map_err(template_refused)?;
        return Ok(Prepared {
            prompt: format!("{prompt}{}", call_format.answer_primer()),
            tokens: None,
            plan: Plan::ForcedCustom {
                name: custom.name.clone(),
                constraint,
            },
            call_format,
            declared: declared(),
            ignored_fields,
        });
    }
    for custom in &params.custom_tools {
        if let infr_chat::CustomToolFormat::Grammar { syntax, definition } = &custom.format {
            be.renderer()
                .validate_custom_grammar(*syntax, definition)
                .map_err(|e| grammar_rejected(e, "tools"))?;
        }
    }
    if matches!(tool_choice, Some(infr_chat::ToolChoice::Required))
        && params
            .custom_tools
            .iter()
            .any(|t| matches!(t.format, infr_chat::CustomToolFormat::Grammar { .. }))
    {
        return Err(infr_server::ParamError {
            param: "tool_choice",
            message: "tool_choice: \"required\" cannot enforce a custom grammar tool alongside \
                      other tools; use tool_choice: {\"type\": \"custom\", \"name\": \"...\"} or \
                      \"auto\""
                .into(),
        }
        .into());
    }
    if let Some(constraint) = be
        .renderer()
        .tool_constraint(tools, tool_choice, params.single_tool_call)
        .map_err(|e| grammar_rejected(e, "tool_choice"))?
    {
        refuse_logprobs_with(params, "tool_choice")?;
        let prompt = be
            .renderer()
            .render_no_think(messages, listed)
            .map_err(template_refused)?;
        return Ok(Prepared {
            prompt: format!("{prompt}{}", call_format.call_primer()),
            tokens: None,
            plan: Plan::ForcedTool(constraint),
            call_format,
            declared: declared(),
            ignored_fields,
        });
    }
    let calls = tools
        .filter(|_| tool_parsing_allowed(tools, tool_choice))
        .map(infr_chat::ToolSchemas::from_tools);
    let Some(format) = &params.response_format else {
        let renderer = be.renderer();
        let render = |thinking| match thinking {
            Some(thinking) => renderer.render_as(messages, listed, thinking),
            None => renderer.render(messages, listed),
        };
        let prompt = if params.messages_api {
            let thinks = infr_chat::thinking_enabled(renderer.engine_cfg());
            let support = || renderer.thinking_support();
            let (prompt, kept) = render_without_what_fails(render, thinking, thinks, support)?;
            if let Some(ask) = params.thinking.filter(|_| kept != thinking) {
                // Without a level left, `thinking` is left out with the effort.
                let beside = kept.is_none() && params.thinking_beside_effort;
                let other = beside.then_some(thinking::THINKING_FIELD);
                for field in std::iter::once(ask.field).chain(other) {
                    if !ignored_fields.contains(&field) {
                        ignored_fields.push(field);
                    }
                }
            }
            thinking = kept;
            prompt
        } else {
            render(thinking).map_err(|e| {
                let ask = params.thinking;
                level_or_messages_refused(renderer, messages, listed, ask, e)
            })?
        };
        let thinking = thinking.map_or_else(
            || infr_chat::thinking_enabled(renderer.engine_cfg()),
            |t| t != infr_chat::Thinking::Off,
        );
        return Ok(Prepared {
            prompt,
            tokens: None,
            plan: Plan::Free {
                tools: calls,
                thinking,
            },
            call_format,
            declared: declared(),
            ignored_fields,
        });
    };
    need_constraint("response_format")?;
    refuse_logprobs_with(params, "response_format")?;
    let callable = tools.filter(|_| calls.is_some());
    let constraint = be
        .renderer()
        .response_constraint(&format.schema(), callable, params.single_tool_call)
        .map_err(|e| grammar_rejected(e, "response_format"))?;
    let mut prompt = be
        .renderer()
        .render_no_think(messages, listed)
        .map_err(template_refused)?;
    // A grammar for the answer alone does not write what comes before it.
    if callable.is_none() {
        prompt.push_str(call_format.answer_primer());
    }
    Ok(Prepared {
        prompt,
        tokens: None,
        plan: Plan::Json { constraint, calls },
        call_format,
        declared: declared(),
        ignored_fields,
    })
}

/// When `tool_choice` forces a single Responses API `custom` tool (`ToolChoice::Custom(name)`
/// or `ToolChoice::Required` over a single custom tool), returns that tool so [`prepare`] can run
/// raw-input generation (with its grammar constraint if `format.type == "grammar"`).
fn forced_custom_tool<'a>(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    custom_tools: &'a [infr_chat::CustomTool],
) -> Result<Option<&'a infr_chat::CustomTool>, infr_server::ParamError> {
    match tool_choice {
        Some(infr_chat::ToolChoice::Custom(name)) => {
            let custom = custom_tools
                .iter()
                .find(|t| t.name == *name)
                .ok_or_else(|| infr_server::ParamError {
                    param: "tool_choice",
                    message: format!("tool_choice {name:?} names no custom tool in `tools`"),
                })?;
            Ok(Some(custom))
        }
        Some(infr_chat::ToolChoice::Required) => {
            let total = tools
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len);
            if total == 1 && custom_tools.len() == 1 {
                Ok(Some(&custom_tools[0]))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

/// A grammar-constrained reply is generated through the constrained decode, which has no logprob
/// tap: a request that asked for them is refused here, naming `logprobs`, rather than answered with
/// an empty `logprobs` object it did not ask for.
fn refuse_logprobs_with(
    params: &infr_server::GenParams,
    param: &'static str,
) -> anyhow::Result<()> {
    if !params.logprobs {
        return Ok(());
    }
    Err(infr_server::ParamError {
        param: "logprobs",
        message: format!("logprobs is not supported with {param}"),
    }
    .into())
}

/// The message the template raised, where `e` is its `raise_exception`.
fn raised(e: &anyhow::Error) -> Option<&str> {
    e.downcast_ref::<infr_chat::TemplateError>()
        .and_then(infr_chat::TemplateError::raised)
}

/// A chat template that refused the messages (`raise_exception`: roles that do not alternate, a
/// system message it forbids) as the [`infr_server::ParamError`] naming `messages`, with the
/// template's own message where that is fit to send; any other error as is.
fn template_refused(e: anyhow::Error) -> anyhow::Error {
    match raised(&e) {
        Some(message) => infr_server::ParamError {
            param: "messages",
            message: thinking::with_what_it_says("the chat template refused the messages", message),
        }
        .into(),
        None => e,
    }
}

/// [`template_refused`] of a render that was asked for a level: where the template renders the
/// same messages without it, the level is what it refused. The probe does not see a level read
/// only with tools or on a later turn.
fn level_or_messages_refused(
    renderer: &infr_llama::chat::OaiRenderer,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    ask: Option<infr_server::ThinkingAsk>,
    e: anyhow::Error,
) -> anyhow::Error {
    let Some(infr_server::ThinkingAsk {
        thinking: infr_chat::Thinking::On {
            effort: Some(effort),
        },
        field,
    }) = ask
    else {
        return template_refused(e);
    };
    let Some(message) = raised(&e) else {
        return e;
    };
    let without = infr_chat::Thinking::On { effort: None };
    match renderer.render_as(messages, tools, without) {
        Ok(_) => infr_server::ParamError {
            param: field,
            message: thinking::template_refused_level(field, effort, message),
        }
        .into(),
        Err(e) => template_refused(e),
    }
}

/// Whether `e` is an error of the template's own, which the same render would meet again.
fn is_template_error(e: &anyhow::Error) -> bool {
    matches!(
        e.downcast_ref::<infr_chat::TemplateError>(),
        Some(infr_chat::TemplateError::Render(e)) if !e.is_transient()
    )
}

/// The Messages route's render of a free reply's prompt, with `thinking` asked of `render`.
/// Where the template fails on that and renders the same messages without it, they are rendered
/// so: the level alone left out first, then all that was asked. Returns the prompt and what it
/// still asks.
///
/// `thinks` is what a render that asks nothing tells the template (`sampling.think`), and
/// `support` is what the template does with the variables: together they say when such a render
/// would repeat one that failed.
///
/// # Errors
///
/// As [`template_refused`] words the last failure. A render that got no answer is the last one.
pub(super) fn render_without_what_fails(
    mut render: impl FnMut(Option<infr_chat::Thinking>) -> anyhow::Result<String>,
    thinking: Option<infr_chat::Thinking>,
    thinks: bool,
    support: impl FnOnce() -> Option<std::sync::Arc<infr_chat::ThinkingSupport>>,
) -> anyhow::Result<(String, Option<infr_chat::Thinking>)> {
    let mut e = match render(thinking) {
        Ok(prompt) => return Ok((prompt, thinking)),
        Err(e) => e,
    };
    let Some(mut tried) = thinking.filter(|_| is_template_error(&e)) else {
        return Err(template_refused(e));
    };
    if matches!(tried, infr_chat::Thinking::On { effort: Some(_) }) {
        tried = infr_chat::Thinking::On { effort: None };
        match render(Some(tried)) {
            Ok(prompt) => return Ok((prompt, Some(tried))),
            Err(bare) => e = bare,
        }
    }
    let plain = infr_chat::ThinkingVars::flag(thinks);
    if !is_template_error(&e) || tried.vars(support().as_deref()) == plain {
        return Err(template_refused(e));
    }
    let prompt = render(None).map_err(template_refused)?;
    Ok((prompt, None))
}

/// A grammar the engine refused, as the [`infr_server::ParamError`] naming the request field at
/// fault — `tools` when a tool's schema is, else `param`; any other error as is.
fn grammar_rejected(e: anyhow::Error, param: &'static str) -> anyhow::Error {
    match e.downcast_ref::<infr_llama::grammar::GrammarRejected>() {
        Some(r) => {
            let param = if r.in_tools { "tools" } else { param };
            infr_server::ParamError {
                param,
                message: format!("{param} cannot be enforced: {r}"),
            }
            .into()
        }
        None => e,
    }
}

/// [`infr_server::ChatGenerator::prepare`] for every serve backend: the request [`prepare`]d once,
/// its prompt tokenized once and counted against the backend's limit, and the token ids carried
/// to [`infr_server::ChatGenerator::chat_prepared`] so generation renders, builds and tokenizes
/// nothing again. A request that is not prepared (`run_chat`) leaves `tokens` empty and tokenizes
/// once inside the backend.
pub(super) fn prepare_for_server(
    be: &dyn GenBackend,
    messages: &[infr_chat::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&infr_chat::ToolChoice>,
    params: &infr_server::GenParams,
) -> anyhow::Result<infr_server::PreparedRequest> {
    let mut prepared = prepare(be, messages, tools, tool_choice, params)?;
    let tokens = be.renderer().encode_ids(&prepared.prompt)?;
    let n = tokens.len();
    prepared.tokens = Some(tokens);
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let ignored_fields = prepared.ignored_fields.clone();
    Ok(infr_server::PreparedRequest::new(
        saturate(n),
        be.max_prompt_tokens().map(saturate),
        prepared,
    )
    .ignoring(ignored_fields))
}

/// A raw completion prompt ready to generate: its token ids (BOS included), tokenized once in
/// [`prepare_completion_for_server`] and passed straight to [`GenBackend::generate_ids`] so
/// generation does not re-tokenize the text.
pub(super) struct PreparedCompletion {
    pub(super) tokens: Vec<u32>,
}

/// [`infr_server::ChatGenerator::prepare_completion`] for every serve backend: tokenize the raw
/// prompt (with BOS when the GGUF asks for one) once, count its tokens against the backend's
/// limit, and carry the token ids to [`infr_server::ChatGenerator::complete_prepared`].
pub(super) fn prepare_completion_for_server(
    be: &dyn GenBackend,
    prompt: &str,
) -> anyhow::Result<infr_server::PreparedRequest> {
    refuse_embedding_only(be)?;
    let renderer = be.renderer();
    let tokens = renderer.encode_ids(&renderer.with_bos(prompt))?;
    let saturate = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    Ok(infr_server::PreparedRequest::new(
        saturate(tokens.len()),
        be.max_prompt_tokens().map(saturate),
        PreparedCompletion { tokens },
    ))
}
