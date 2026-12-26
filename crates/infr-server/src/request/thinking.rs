//! What a chat request asks of the model's reasoning: `reasoning_effort` and
//! `chat_template_kwargs.enable_thinking`.
//!
//! A refusal here is of a field's value, and a client that reads "unsupported parameter" or the
//! like beside a field's name drops the field and retries. So none of these messages says so,
//! and none echoes what the client sent.

use infr_chat::{Effort, Thinking};
use serde_json::Value;

use crate::ParamError;

/// The effort that switches reasoning off.
const NO_EFFORT: &str = "none";

const EFFORT_FIELD: &str = "reasoning_effort";
const SWITCH_FIELD: &str = "chat_template_kwargs.enable_thinking";

/// The reasoning a request asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingAsk {
    pub thinking: Thinking,
    /// The request field that asked, to name in a refusal.
    pub field: &'static str,
}

/// The request's [`ThinkingAsk`], `None` where neither field says anything.
pub(super) fn parse(
    effort: Option<&Value>,
    kwargs: Option<&Value>,
) -> Result<Option<ThinkingAsk>, ParamError> {
    let effort = parse_effort(effort)?;
    let switch = parse_switch(kwargs)?;
    let contradicts = match (effort, switch) {
        (Some(effort), Some(on)) => (effort == Thinking::Off) == on,
        _ => false,
    };
    if contradicts {
        return Err(ParamError {
            param: EFFORT_FIELD,
            message: format!("{EFFORT_FIELD} and {SWITCH_FIELD} contradict each other"),
        });
    }
    let asked = |thinking, field| ThinkingAsk { thinking, field };
    Ok(match (effort, switch) {
        (Some(thinking), _) => Some(asked(thinking, EFFORT_FIELD)),
        (None, Some(true)) => Some(asked(Thinking::On { effort: None }, SWITCH_FIELD)),
        (None, Some(false)) => Some(asked(Thinking::Off, SWITCH_FIELD)),
        (None, None) => None,
    })
}

fn parse_effort(v: Option<&Value>) -> Result<Option<Thinking>, ParamError> {
    let level = match v {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) if s == NO_EFFORT => return Ok(Some(Thinking::Off)),
        Some(v) => v
            .as_str()
            .and_then(|s| Effort::ALL.into_iter().find(|e| e.as_str() == s)),
    };
    match level {
        Some(effort) => Ok(Some(Thinking::On {
            effort: Some(effort),
        })),
        None => {
            let levels = Effort::ALL.map(Effort::as_str).join(", ");
            Err(ParamError {
                param: EFFORT_FIELD,
                message: format!("{EFFORT_FIELD} must be null or one of {NO_EFFORT}, {levels}"),
            })
        }
    }
}

/// `chat_template_kwargs.enable_thinking`. The other keys are refused by
/// [`crate::unsupported::check`].
fn parse_switch(kwargs: Option<&Value>) -> Result<Option<bool>, ParamError> {
    let kwargs = match kwargs {
        Some(Value::Object(kwargs)) => kwargs,
        Some(v) if crate::unsupported::asks(Some(v)) => {
            return Err(ParamError {
                param: "chat_template_kwargs",
                message: "chat_template_kwargs must be an object".into(),
            });
        }
        _ => return Ok(None),
    };
    match kwargs.get("enable_thinking") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(on)) => Ok(Some(*on)),
        Some(_) => Err(ParamError {
            param: SWITCH_FIELD,
            message: format!("{SWITCH_FIELD} must be true or false"),
        }),
    }
}
