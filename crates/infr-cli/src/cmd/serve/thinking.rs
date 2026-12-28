//! Whether the served model can give the reasoning a request asks for.
//!
//! A level the model cannot take is a bad value, and a client that reads "unsupported parameter"
//! or the like beside a field's name drops the field and retries, so those words are only for a
//! model that does not reason at all. Off is refused only where the template reads the level
//! and shows that it cannot be told, and a level only where the model does not reason or the
//! template raises on it: otherwise the template is told what was asked, which may have no
//! effect.

use infr_chat::{Effort, Thinking, ThinkingSupport};
use infr_llama::chat::OaiRenderer;
use infr_server::{ParamError, ThinkingAsk};

/// What a client reads as "drop the field", in lower case.
pub(super) const CLIENT_DROP_PHRASES: [&str; 4] = [
    "unsupported parameter",
    "unsupported_parameter",
    "unrecognized request argument",
    "unknown parameter",
];

/// The request field that asks for reasoning on or off, beside a level.
pub(super) const THINKING_FIELD: &str = "thinking";

/// What is made of a request's [`ThinkingAsk`].
#[derive(Default)]
pub(super) struct Resolved {
    /// The reasoning to render with, `None` to leave the prompt as `sampling.think` has it.
    pub(super) thinking: Option<Thinking>,
    /// The fields that asked for what the model cannot give and was left out.
    pub(super) ignored_fields: Vec<&'static str>,
}

impl Resolved {
    fn render(thinking: Thinking) -> Self {
        Self {
            thinking: Some(thinking),
            ignored_fields: Vec::new(),
        }
    }
}

/// The reasoning to render `ask` with. `free` says that the reply is not held to a grammar,
/// which alone switches reasoning off whatever the template can be told. `ignore` leaves out
/// what the model cannot follow instead of refusing it: a level the template refuses leaves the
/// reasoning on without one. `beside` says that `thinking` asked for reasoning beside the level.
///
/// # Errors
///
/// Without `ignore`: the model does not reason and is asked for a level, its template refuses
/// the level, or the template reads the level and shows that it cannot be told not to reason.
pub(super) fn resolve(
    renderer: &OaiRenderer,
    ask: ThinkingAsk,
    free: bool,
    ignore: bool,
    beside: bool,
) -> Result<Resolved, ParamError> {
    let ThinkingAsk { thinking, field } = ask;
    let cannot = |instead: Option<Thinking>, message: String| {
        if ignore {
            return Ok(Resolved {
                thinking: instead,
                ignored_fields: vec![field],
            });
        }
        Err(ParamError {
            param: field,
            message,
        })
    };
    if !renderer.may_reason() {
        // Whatever asks for reasoning is left out, with a level or without.
        if ignore && matches!(thinking, Thinking::On { .. }) {
            let other = beside.then_some(THINKING_FIELD);
            return Ok(Resolved {
                thinking: None,
                ignored_fields: std::iter::once(field).chain(other).collect(),
            });
        }
        return match thinking {
            Thinking::On { effort: Some(_) } => cannot(
                None,
                format!(
                    "unsupported parameter: {field} is not supported by this model, which does \
                     not reason"
                ),
            ),
            _ => Ok(Resolved::default()),
        };
    }
    let support = renderer.thinking_support();
    match (thinking, support.as_deref()) {
        (
            Thinking::On {
                effort: Some(effort),
            },
            Some(support),
        ) => match support.refusal(effort) {
            Some(raised) => cannot(
                Some(Thinking::On { effort: None }),
                refused_level(field, effort, support, raised),
            ),
            None => Ok(Resolved::render(thinking)),
        },
        // A client sends `none` by default, so no switch is not enough to refuse it: a prompt
        // that ends inside a reasoning block has it closed, and a template that reads neither
        // variable says nothing either way.
        (Thinking::Off, Some(support))
            if free && support.reads_effort() && support.can_switch_off() == Some(false) =>
        {
            cannot(
                None,
                format!("{field}: this model's chat template cannot switch reasoning off"),
            )
        }
        _ => Ok(Resolved::render(thinking)),
    }
}

/// The refusal of the `effort` that `field` asked for: the levels the template takes, or what it
/// said where they are not told apart.
fn refused_level(field: &str, effort: Effort, support: &ThinkingSupport, raised: &str) -> String {
    // Only the chat route refuses a level, and `none` is a value of its field.
    let none = (support.can_switch_off() == Some(true)).then_some("none");
    let takes = match support.accepted_levels() {
        Some(levels) => {
            let levels = levels.into_iter().map(Effort::as_str);
            Some(
                none.into_iter()
                    .chain(levels)
                    .collect::<Vec<_>>()
                    .join(", "),
            )
        }
        // The template refuses this level and tells none apart: it refuses every one.
        None => none.map(|none| format!("only {none}")),
    };
    match takes {
        Some(takes) => format!(
            "{field} \"{}\" is not a level this model takes; it takes {takes}",
            effort.as_str()
        ),
        None => template_refused_level(field, effort, raised),
    }
}

/// The refusal of `effort` in the template's own words.
pub(super) fn template_refused_level(field: &str, effort: Effort, raised: &str) -> String {
    let refused = format!("{field} \"{}\"", effort.as_str());
    with_what_it_says(
        &format!("{refused}: the chat template refused the level"),
        raised,
    )
}

/// `refusal`, followed by what the template raised where that is fit to send.
pub(super) fn with_what_it_says(refusal: &str, raised: &str) -> String {
    match template_says(raised) {
        Some(said) => format!("{refusal}: {said}"),
        None => refusal.to_owned(),
    }
}

/// A template's message, fit to send: one line, bounded, and `None` where it holds words a
/// client would act on. The template comes with the model file, so it is not trusted.
fn template_says(message: &str) -> Option<String> {
    let line: String = message
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let line = infr_chat::bounded_message(&line);
    let lower = line.to_lowercase();
    let line = line.trim();
    (!line.is_empty() && !CLIENT_DROP_PHRASES.iter().any(|p| lower.contains(p)))
        .then(|| line.to_owned())
}
