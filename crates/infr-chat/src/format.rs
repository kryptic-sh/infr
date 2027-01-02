//! Which way a model writes its tool calls, told from its chat template and vocabulary.

use tknz::Tokenizer;

use crate::harmony::template_is_harmony;
use crate::markers::{COHERE_MARKERS, Marker, MarkerIds};
use crate::{ToolCall, ToolSchemas};

/// The form a model's template teaches it to write a tool call in, which decides how a call is
/// primed, constrained and read back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// Calls in `<tool_call>` tags, and every other dialect [`crate::parse_any_tool_calls`] reads.
    #[default]
    Tagged,
    /// Mistral's `[TOOL_CALLS]name[ARGS]{json}`, its markers being control tokens.
    Mistral {
        /// The template writes `[CALL_ID]id` between the name and `[ARGS]`.
        call_id: bool,
    },
    /// OpenAI's harmony: every message of a reply opens with a header naming its channel, and a
    /// call is a message to `functions.NAME`.
    Harmony,
    /// Cohere2MoE / North Code: reasoning in `<|START_THINKING|>`…`<|END_THINKING|>`, text in
    /// `<|START_TEXT|>`…`<|END_TEXT|>`, and a call in `<|START_ACTION|>[{"tool_name": …,
    /// "parameters": …}]<|END_ACTION|>`.
    Cohere2Moe,
}

impl OutputFormat {
    /// The format of the model with chat template `template` and vocabulary `tokenizer`.
    pub fn detect(template: Option<&str>, tokenizer: &Tokenizer) -> Self {
        let Some(template) = template else {
            return Self::Tagged;
        };
        match MarkerIds::of(tokenizer) {
            Some(ids)
                if Self::template_is_mistral(template)
                    && ids.id(Marker::ToolCalls).is_some()
                    && ids.id(Marker::Args).is_some() =>
            {
                Self::Mistral {
                    call_id: template.contains(Marker::CallId.token_text())
                        && ids.id(Marker::CallId).is_some(),
                }
            }
            Some(ids) if template_is_harmony(template) && ids.id(Marker::Message).is_some() => {
                Self::Harmony
            }
            Some(ids)
                if Self::template_is_cohere(template)
                    && COHERE_MARKERS.iter().all(|&m| ids.id(m).is_some()) =>
            {
                Self::Cohere2Moe
            }
            _ => Self::Tagged,
        }
    }

    /// Whether `template` writes Mistral's calls: [`Self::detect`]'s half that needs no
    /// vocabulary, for a caller that would have to load one.
    pub fn template_is_mistral(template: &str) -> bool {
        [Marker::ToolCalls, Marker::Args]
            .iter()
            .all(|m| template.contains(m.token_text()))
    }

    /// Whether `template` writes Cohere2MoE's reply blocks: [`Self::detect`]'s half that needs no
    /// vocabulary, for a caller that would have to load one.
    pub fn template_is_cohere(template: &str) -> bool {
        [Marker::TextStart, Marker::ActionStart]
            .iter()
            .all(|m| template.contains(m.token_text()))
    }

    /// Whether `template` is one [`Self::detect`] may read as other than [`Self::Tagged`], which
    /// needs no vocabulary, for a caller that would have to load one.
    pub fn template_may_be_marked(template: &str) -> bool {
        Self::template_is_mistral(template)
            || template_is_harmony(template)
            || Self::template_is_cohere(template)
    }

    /// The prompt text that opens a call, for a reply that must be one.
    pub fn call_primer(self) -> &'static str {
        match self {
            Self::Tagged => "<tool_call>\n",
            Self::Mistral { .. } => Marker::ToolCalls.token_text(),
            Self::Harmony => "<|channel|>commentary to=functions.",
            Self::Cohere2Moe => Marker::ActionStart.token_text(),
        }
    }

    /// The prompt text that opens the answer, for a reply that must be one and nothing before it.
    pub fn answer_primer(self) -> &'static str {
        match self {
            Self::Tagged | Self::Mistral { .. } => "",
            Self::Harmony => "<|channel|>final<|message|>",
            Self::Cohere2Moe => Marker::TextStart.token_text(),
        }
    }

    /// What the reply's reader is to be given ahead of the reply to `prompt`: the part of the
    /// reply's opening that `prompt` already holds. `None` where there is none. For
    /// [`Self::Tagged`] that is the `<think>` a template opens; for harmony, the header the
    /// prompt ends in; for Cohere2MoE, the reasoning block the prompt opens, its start and, where
    /// thinking is off, its end too.
    pub fn reply_prefill(self, prompt: &str) -> Option<String> {
        match self {
            Self::Tagged | Self::Mistral { .. } => {
                crate::prompt_prefills_think(prompt).then(|| "<think>".to_owned())
            }
            Self::Harmony => {
                let start = Marker::Start.token_text();
                let tail = &prompt[prompt.rfind(start)? + start.len()..];
                let header = tail.strip_prefix("assistant")?;
                (!header.is_empty()).then(|| {
                    [Marker::Channel, Marker::Message, Marker::Constrain]
                        .iter()
                        .fold(header.to_owned(), |text, m| {
                            text.replace(m.token_text(), m.as_str())
                        })
                })
            }
            Self::Cohere2Moe => {
                let prompt = prompt.trim_end();
                let (start, end) = (Marker::ThinkingStart, Marker::ThinkingEnd);
                let closed = prompt
                    .strip_suffix(end.token_text())
                    .is_some_and(|rest| rest.ends_with(start.token_text()));
                if closed {
                    Some([start.as_str(), end.as_str()].concat())
                } else {
                    prompt
                        .ends_with(start.token_text())
                        .then(|| start.as_str().to_owned())
                }
            }
        }
    }

    /// What a reply that is calls starts with, as it decodes.
    pub fn call_opener(self) -> &'static str {
        match self {
            Self::Tagged => "<tool_call>",
            Self::Mistral { .. } => Marker::ToolCalls.as_str(),
            Self::Harmony => "\u{FDD7}commentary to=functions.",
            Self::Cohere2Moe => Marker::ActionStart.as_str(),
        }
    }

    /// The calls in the decoded `text`, and what is left of it: for a reply a grammar held to this
    /// format.
    pub fn parse_calls(self, text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
        match self {
            Self::Tagged => crate::parse_hermes_tool_calls(text, tools),
            Self::Mistral { .. } => crate::stream::parse_marked(text, tools),
            Self::Harmony => crate::stream::parse_harmony(text, tools, false),
            Self::Cohere2Moe => crate::stream::parse_cohere(text, tools),
        }
    }

    /// [`Self::parse_calls`] for a reply that may make one call: the first is returned, the
    /// later ones are dropped, a call started after it and not finished included, and the other
    /// text is left.
    pub fn parse_first_call(self, text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
        match self {
            Self::Tagged => {
                let text = crate::stream::one_call_prefix(text, tools);
                let (rest, mut calls) = crate::parse_hermes_tool_calls(text, tools);
                calls.truncate(1);
                (rest, calls)
            }
            Self::Mistral { .. } => crate::stream::parse_marked_first(text, tools),
            Self::Harmony => crate::stream::parse_harmony(text, tools, true),
            Self::Cohere2Moe => crate::stream::parse_cohere_first(text, tools),
        }
    }
}

#[cfg(test)]
#[path = "format_tests.rs"]
mod tests;
