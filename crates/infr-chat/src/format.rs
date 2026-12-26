//! Which way a model writes its tool calls, told from its chat template and vocabulary.

use tokenizers::Tokenizer;

use crate::markers::{Marker, MarkerIds};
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
}

impl OutputFormat {
    /// The format of the model with chat template `template` and vocabulary `tokenizer`.
    pub fn detect(template: Option<&str>, tokenizer: &Tokenizer) -> Self {
        let Some(template) = template else {
            return Self::Tagged;
        };
        match MarkerIds::of(tokenizer) {
            Some(ids) if Self::template_is_mistral(template) => Self::Mistral {
                call_id: template.contains(Marker::CallId.token_text())
                    && ids.id(Marker::CallId).is_some(),
            },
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

    /// The prompt text that opens a call, for a reply that must be one.
    pub fn call_primer(self) -> &'static str {
        match self {
            Self::Tagged => "<tool_call>\n",
            Self::Mistral { .. } => Marker::ToolCalls.token_text(),
        }
    }

    /// What a reply that is calls starts with, as it decodes.
    pub fn call_opener(self) -> &'static str {
        match self {
            Self::Tagged => "<tool_call>",
            Self::Mistral { .. } => Marker::ToolCalls.as_str(),
        }
    }

    /// The calls in the decoded `text`, and what is left of it: for a reply a grammar held to this
    /// format.
    pub fn parse_calls(self, text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
        match self {
            Self::Tagged => crate::parse_hermes_tool_calls(text, tools),
            Self::Mistral { .. } => crate::stream::parse_marked(text, tools),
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
        }
    }
}

#[cfg(test)]
#[path = "format_tests.rs"]
mod tests;
