//! What a chat request asks for that this server cannot give: unknown message roles, and fields
//! that change what a correct reply is.

use serde_json::Value;

use crate::ChatRequest;

/// The roles a chat message may have.
const ROLES: [&str; 5] = ["system", "developer", "user", "assistant", "tool"];

/// How much of a client's own key a refusal repeats, in characters.
pub const ECHOED_KEY_CAPACITY: usize = 64;

/// The field a request is refused for.
pub struct Unsupported {
    /// The `param` of the `400`: the field, indexed for one inside `messages`.
    pub param: String,
    pub message: String,
}

impl Unsupported {
    fn parameter(param: String, detail: &str) -> Self {
        Self {
            message: format!(
                "unsupported parameter: {param}{detail} is not supported by this server"
            ),
            param,
        }
    }
}

/// Refuse the first thing `req` asks for that would be silently left out of the reply.
///
/// # Errors
///
/// Naming the field at fault.
pub fn check(req: &ChatRequest) -> Result<(), Unsupported> {
    for (i, m) in req.messages.iter().enumerate() {
        let param = || format!("messages[{i}].role");
        if m.role == "function" {
            return Err(Unsupported::parameter(param(), " \"function\""));
        }
        if !ROLES.contains(&m.role.as_str()) {
            return Err(Unsupported {
                message: format!(
                    "{}: unknown role {:?}; expected one of {}",
                    param(),
                    m.role,
                    ROLES.join(", ")
                ),
                param: param(),
            });
        }
        if asks(m.function_call.as_ref()) {
            let param = format!("messages[{i}].function_call");
            return Err(Unsupported::parameter(param, ""));
        }
    }
    // Only `enable_thinking` reaches the template, so any other key that asks for something
    // would be left out of the prompt.
    if let Some(Value::Object(kwargs)) = &req.chat_template_kwargs {
        for (key, value) in kwargs {
            if key != "enable_thinking" && asks(Some(value)) {
                let param = format!("chat_template_kwargs.{}", short_name(key));
                return Err(Unsupported::parameter(param, ""));
            }
        }
    }
    let function_call = req.function_call.as_ref();
    let modalities = req.modalities.as_ref();
    for (name, detail, refused) in [
        ("functions", "", asks(req.functions.as_ref())),
        (
            "function_call",
            "",
            asks(function_call) && function_call.and_then(Value::as_str) != Some("none"),
        ),
        ("modalities", " with \"audio\"", includes_audio(modalities)),
        ("audio", "", asks(req.audio.as_ref())),
        (
            "web_search_options",
            "",
            asks(req.web_search_options.as_ref()),
        ),
        ("moderation", "", asks(req.moderation.as_ref())),
    ] {
        if refused {
            return Err(Unsupported::parameter(name.into(), detail));
        }
    }
    Ok(())
}

/// A name the client sent, bounded and on one line, for a refusal to repeat.
pub fn short_name(key: &str) -> String {
    key.chars()
        .take(ECHOED_KEY_CAPACITY)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// Whether a field asks for something: it is there and not `null`, `false`, `""` or `[]`. An
/// empty object does ask, as `web_search_options: {}` turns the search on.
pub fn asks(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(_) => true,
    }
}

fn includes_audio(modalities: Option<&Value>) -> bool {
    match modalities {
        Some(Value::Array(a)) => a.iter().any(|m| m == "audio"),
        Some(m) => m == "audio",
        None => false,
    }
}
