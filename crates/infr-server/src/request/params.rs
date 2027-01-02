//! The validated generation parameters of one request, and the checks on them.

use std::borrow::Cow;

use serde_json::Value;

use super::logit_bias::parse_logit_bias;
use super::*;

/// The validated, per-request generation config handed to [`ChatGenerator::chat`]. `None` fields
/// mean "the request didn't say" — the generator leaves the process default (`INFR_TEMP` /
/// `INFR_TOP_K` / `INFR_TOP_P` / `INFR_MAX_NEW`) in charge for exactly those.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenParams {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<usize>,
    pub min_p: Option<f32>,
    /// `(token id, bias)` pairs in ascending id order. Ids are checked against the model's
    /// vocabulary by [`check_vocab`](Self::check_vocab), which needs the routed generator.
    pub logit_bias: Vec<(u32, f32)>,
    /// OpenAI `logprobs`: include each generated token's log probability in the reply.
    pub logprobs: bool,
    /// How many most likely alternatives to include per token. `0` with `logprobs` on reports
    /// only the chosen token. `MAX_TOP_LOGPROBS` when `top_logprobs` is absent with `logprobs`
    /// on, matching llama.cpp.
    pub top_logprobs: usize,
    /// Already normalised: empty strings dropped (an empty stop would fire on the first token).
    pub stop: Vec<String>,
    /// Match [`stop`](Self::stop) only outside the reply's reasoning, as Anthropic's API does;
    /// off, one written while the model reasons ends the reply too.
    pub stop_outside_reasoning: bool,
    /// `None` for free text. Not sampling, but the same "what this request asked for" the rest of
    /// this struct carries to the generator.
    pub response_format: Option<ResponseFormat>,
    /// The reply may make one tool call at most (`parallel_tool_calls: false`): the generator
    /// sends the first complete call and drops any after it, and stops generating there where it
    /// can tell that the call has ended. Calls replayed in the history are not limited by it.
    pub single_tool_call: bool,
    /// Where in the request's `tools` the ones stand that the reply may call and the prompt
    /// must not list ([`prompt_tools`](Self::prompt_tools)): the conversation itself defines
    /// them, as after a `tool_reference` of the Messages API. In ascending order.
    pub unlisted_tools: Vec<usize>,
    /// What the request asks of the model's reasoning. `None` leaves `sampling.think` in
    /// charge.
    pub thinking: Option<ThinkingAsk>,
    /// The request is the Messages API's, whose clients send the same fields whatever the model:
    /// reasoning asked for that the model cannot give is left out
    /// ([`PreparedRequest::ignoring`](crate::PreparedRequest::ignoring)) rather than refused.
    /// That API also makes a tool result and the text after it one turn, so where system
    /// messages are folded, a user turn they part from a result still joins it.
    pub messages_api: bool,
    /// The Messages API's `thinking` asked for reasoning beside an effort, which alone
    /// [`thinking`](Self::thinking) names.
    pub thinking_beside_effort: bool,
    /// Custom tools declared on `/v1/responses` (`type: "custom"`), carrying their names and
    /// input format (`text` or `grammar`) so preparation can validate/enforce grammars and
    /// response builders can emit `custom_tool_call` items. Empty on every other route.
    pub custom_tools: Vec<infr_chat::CustomTool>,
    /// Which client's prefix cache this request may use: the index of the API key it presented,
    /// when the prefix cache is kept apart per key; otherwise `None`, the one cache every request
    /// shares. An index, never the key, so nothing that logs or reports it can leak the token.
    pub tenant: Option<u32>,
    /// Soft session-affinity hint (`prompt_cache_key`, `metadata.user_id`, or `x-session-id`),
    /// hashed to a `u64` so multi-slot engines prefer keeping this session's warm slot intact
    /// across unrelated side requests.
    pub session: Option<u64>,
    /// The reply is streamed. A streamed reply drops an incomplete UTF-8 tail the model ends on,
    /// as llama.cpp's does; a non-streamed one returns it as U+FFFD.
    pub stream: bool,
}

/// OpenAI's upper bound for `top_logprobs`.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// OpenAI's bound on the number of stop sequences.
const MAX_STOP_SEQUENCES: usize = 4;

/// The longest stop sequence accepted. The matcher compares the reply's tail against each one as
/// it grows, so their length is bounded.
pub(super) const STOP_SEQUENCE_MAX_BYTES: usize = 4096;

impl GenParams {
    /// Validate + normalise the request's sampling fields. Out-of-range values are a 400, NEVER a
    /// silent clamp and never a panic (OpenAI's own ranges, and llama.cpp's for its extensions).
    /// An `n` above 1 is a 400 too: the server returns one choice, and a reply shaped as if it had
    /// more would be wrong.
    ///
    /// # Errors
    ///
    /// The first field found at fault.
    pub fn from_request(req: &ChatRequest) -> Result<Self, ParamError> {
        let unsupported = |param: &'static str, what: &str| ParamError {
            param,
            message: format!("{param}: {what} is not supported by this server"),
        };
        match whole_number("n", req.n.as_ref())? {
            None | Some(1) => {}
            Some(n) if n < 1 => {
                return Err(ParamError {
                    param: "n",
                    message: format!("n must be >= 1, got {n}"),
                });
            }
            Some(n) => return Err(unsupported("n", &format!("returning {n} choices"))),
        }
        let logprobs = req.logprobs.unwrap_or(false);
        let top_logprobs = parse_top_logprobs(req.top_logprobs.as_ref(), logprobs)?;
        if req.stream_options.is_some() && !req.stream {
            return Err(ParamError {
                param: "stream_options",
                message: "stream_options is only valid when stream is true".into(),
            });
        }

        let rng = |param: &'static str,
                   v: Option<f32>,
                   lo: f32,
                   hi: f32|
         -> Result<Option<f32>, ParamError> {
            match v {
                Some(x) if !x.is_finite() || x < lo || x > hi => Err(ParamError {
                    param,
                    message: format!("{param} must be between {lo} and {hi}, got {x}"),
                }),
                other => Ok(other),
            }
        };

        let top_k = parse_top_k(req.top_k.as_ref())?;

        let stop = parse_stop(req.stop.as_ref())?;

        if let Some(p) = req.repeat_penalty
            && !valid_repeat_penalty(p)
        {
            return Err(ParamError {
                param: "repeat_penalty",
                message: format!(
                    "repeat_penalty must be finite and > 0 with a finite reciprocal, got {p}"
                ),
            });
        }

        let repeat_last_n = parse_repeat_last_n(req.repeat_last_n.as_ref())?;

        let logit_bias = parse_logit_bias(req.logit_bias.as_ref())?;

        Ok(Self {
            // OpenAI renamed `max_tokens` -> `max_completion_tokens`; the new name wins.
            max_tokens: req.max_completion_tokens.or(req.max_tokens),
            temperature: rng(
                "temperature",
                req.temperature,
                *TEMPERATURE_RANGE.start(),
                *TEMPERATURE_RANGE.end(),
            )?,
            top_p: rng("top_p", req.top_p, *TOP_P_RANGE.start(), *TOP_P_RANGE.end())?,
            top_k,
            seed: req.seed,
            presence_penalty: rng(
                "presence_penalty",
                req.presence_penalty,
                *PENALTY_RANGE.start(),
                *PENALTY_RANGE.end(),
            )?,
            frequency_penalty: rng(
                "frequency_penalty",
                req.frequency_penalty,
                *PENALTY_RANGE.start(),
                *PENALTY_RANGE.end(),
            )?,
            repeat_penalty: req.repeat_penalty,
            repeat_last_n,
            min_p: rng("min_p", req.min_p, *MIN_P_RANGE.start(), *MIN_P_RANGE.end())?,
            logit_bias,
            logprobs,
            top_logprobs,
            stop,
            // The Messages route's own, which sets them.
            stop_outside_reasoning: false,
            messages_api: false,
            thinking_beside_effort: false,
            response_format: ResponseFormat::from_request(req.response_format.as_ref())?,
            single_tool_call: parse_single_tool_call(req.parallel_tool_calls.as_ref())?,
            unlisted_tools: Vec::new(),
            custom_tools: Vec::new(),
            thinking: super::thinking::parse(
                req.reasoning_effort.as_ref(),
                req.chat_template_kwargs.as_ref(),
            )?,
            // Not the request's to say: the handler sets it from the key the request presented.
            tenant: None,
            session: session_hint_from_value(req.prompt_cache_key.as_ref()),
            stream: req.stream,
        })
    }

    /// The `tools` array the prompt lists: `tools`, the request's, without the
    /// [`unlisted_tools`](Self::unlisted_tools).
    pub fn prompt_tools<'a>(&self, tools: Option<&'a Value>) -> Option<Cow<'a, Value>> {
        let tools = tools?;
        let Some(all) = tools.as_array().filter(|_| !self.unlisted_tools.is_empty()) else {
            return Some(Cow::Borrowed(tools));
        };
        let mut unlisted = self.unlisted_tools.iter().peekable();
        let listed = all
            .iter()
            .enumerate()
            .filter(|(i, _)| unlisted.next_if(|&u| u == i).is_none())
            .map(|(_, tool)| tool.clone())
            .collect();
        Some(Cow::Owned(Value::Array(listed)))
    }

    /// The `logit_bias` ids against the routed model's vocabulary: an id at or past `vocab` names
    /// no token, so the request is a 400 rather than a bias that silently does nothing.
    ///
    /// # Errors
    ///
    /// Naming `logit_bias` and the first such id.
    pub fn check_vocab(&self, vocab: usize) -> Result<(), ParamError> {
        match self.logit_bias.iter().find(|&&(t, _)| t as usize >= vocab) {
            Some(&(t, _)) => Err(ParamError {
                param: "logit_bias",
                message: format!(
                    "logit_bias names token {t}, but the model's vocabulary has {vocab} tokens"
                ),
            }),
            None => Ok(()),
        }
    }
}

/// Whether `parallel_tool_calls` limits the reply to one call: only `false` does.
fn parse_single_tool_call(v: Option<&serde_json::Value>) -> Result<bool, ParamError> {
    match v {
        None | Some(serde_json::Value::Null | serde_json::Value::Bool(true)) => Ok(false),
        Some(serde_json::Value::Bool(false)) => Ok(true),
        Some(_) => Err(ParamError {
            param: "parallel_tool_calls",
            message: "parallel_tool_calls must be true or false".into(),
        }),
    }
}

/// `top_logprobs`, 0 when the request asks for no alternatives. It needs `logprobs`.
fn parse_top_logprobs(v: Option<&serde_json::Value>, logprobs: bool) -> Result<usize, ParamError> {
    // llama.cpp's default when `logprobs` is true and `top_logprobs` is absent; an explicit 0
    // asks for the chosen token's probability and no alternatives.
    let top_logprobs = match whole_number("top_logprobs", v)? {
        None if logprobs => MAX_TOP_LOGPROBS,
        None | Some(0) => 0,
        Some(k) if k < 0 => {
            return Err(ParamError {
                param: "top_logprobs",
                message: format!("top_logprobs must be >= 0, got {k}"),
            });
        }
        Some(k) if k > MAX_TOP_LOGPROBS as i64 => {
            return Err(ParamError {
                param: "top_logprobs",
                message: format!("top_logprobs must be at most {MAX_TOP_LOGPROBS}, got {k}"),
            });
        }
        Some(k) => k as usize,
    };
    if top_logprobs > 0 && !logprobs {
        return Err(ParamError {
            param: "top_logprobs",
            message: "top_logprobs requires logprobs to be set to true".into(),
        });
    }
    Ok(top_logprobs)
}

/// `top_k`: absent, or a count that fits llama.cpp's signed 32-bit integer.
fn parse_top_k(v: Option<&serde_json::Value>) -> Result<Option<usize>, ParamError> {
    Ok(match whole_number("top_k", v)? {
        // 0 = "no top-k" in llama.cpp; negative is meaningless.
        Some(k) if k < 0 => {
            return Err(ParamError {
                param: "top_k",
                message: format!("top_k must be >= 0, got {k}"),
            });
        }
        Some(k) => match i32::try_from(k).ok().and_then(|v| usize::try_from(v).ok()) {
            Some(v) => Some(v),
            None => {
                return Err(ParamError {
                    param: "top_k",
                    message: format!("top_k must be at most {}, got {k}", i32::MAX),
                });
            }
        },
        None => None,
    })
}

/// `stop` as a list: a string or an array of strings, empty ones dropped.
fn parse_stop(v: Option<&serde_json::Value>) -> Result<Vec<String>, ParamError> {
    let stop = match v {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(a)) => {
            let mut v = Vec::with_capacity(a.len());
            for item in a {
                match item.as_str() {
                    Some(s) => v.push(s.to_string()),
                    None => {
                        return Err(ParamError {
                            param: "stop",
                            message: "stop must be a string or an array of strings".into(),
                        });
                    }
                }
            }
            v
        }
        Some(_) => {
            return Err(ParamError {
                param: "stop",
                message: "stop must be a string or an array of strings".into(),
            });
        }
    };
    if stop.len() > MAX_STOP_SEQUENCES {
        return Err(ParamError {
            param: "stop",
            message: format!(
                "at most {MAX_STOP_SEQUENCES} stop sequences are supported, got {}",
                stop.len()
            ),
        });
    }
    if stop.iter().any(|s| s.len() > STOP_SEQUENCE_MAX_BYTES) {
        return Err(ParamError {
            param: "stop",
            message: format!(
                "each stop sequence must be at most {STOP_SEQUENCE_MAX_BYTES} bytes long"
            ),
        });
    }
    // An empty stop string would match at every position — drop it rather than dead-stop.
    Ok(stop.into_iter().filter(|s| !s.is_empty()).collect())
}

/// `repeat_last_n`: absent, or a window that fits llama.cpp's.
fn parse_repeat_last_n(v: Option<&serde_json::Value>) -> Result<Option<usize>, ParamError> {
    Ok(match whole_number("repeat_last_n", v)? {
        None => None,
        Some(k) if k < 0 => {
            return Err(ParamError {
                param: "repeat_last_n",
                message: format!("repeat_last_n must be >= 0, got {k}"),
            });
        }
        Some(k) if k > MAX_REPEAT_LAST_N as i64 => {
            return Err(ParamError {
                param: "repeat_last_n",
                message: format!("repeat_last_n must be at most {MAX_REPEAT_LAST_N}, got {k}"),
            });
        }
        Some(k) => Some(k as usize),
    })
}

/// The checks that need the routed model, one rule for both generation routes: whether its
/// backend reports log probabilities, then whether `logit_bias` names ids in its vocabulary. With
/// no engine (a headless state) they pass, and the request is answered `500` further on.
pub fn check_against_model(params: &GenParams, entry: &ModelEntry) -> Result<(), ParamError> {
    let Some(engine) = entry.resident_engine() else {
        return Ok(());
    };
    if params.logprobs && !engine.supports_logprobs() {
        return Err(ParamError {
            param: "logprobs",
            message: "logprobs: returning log probabilities is not supported by this backend"
                .into(),
        });
    }
    // Asked only of a request that carries a bias.
    if !params.logit_bias.is_empty() {
        params.check_vocab(engine.vocab_size())?;
    }
    Ok(())
}

/// Deterministic 64-bit FNV-1a hash of a non-empty session hint string (`None` when empty).
pub fn session_key_hash(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in trimmed.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(hash)
}

/// Extract a hashed session affinity key from a JSON string value (`None` if absent or not a
/// non-empty string).
pub fn session_hint_from_value(v: Option<&Value>) -> Option<u64> {
    v.and_then(Value::as_str).and_then(session_key_hash)
}
