//! The request wire format and its validation: the chat request body, the per-request
//! generation parameters and the parameter errors they raise.

use super::*;

// ---------------------------------------------------------------------------
// Request DTOs
// ---------------------------------------------------------------------------

/// Top-level chat completion request (OpenAI wire format).
///
/// A field this struct does not declare is IGNORED (no `deny_unknown_fields`), so that an OpenAI
/// client sending `user` or `store` is not refused; llama.cpp's `grammar` is one. A declared
/// field with an invalid value is a `400` ([`GenParams::from_request`]), and so is `n` above 1
/// or a field asking for something the server does not do, such as `functions`.
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    /// Absent, `null` or unknown is the default model.
    #[serde(default, deserialize_with = "null_is_default")]
    pub model: String,
    pub messages: Vec<ChatMessageDto>,
    #[serde(default, deserialize_with = "null_is_default")]
    pub stream: bool,
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
    /// OpenAI `tool_choice`: `"auto"` | `"required"` | `"none"` | `{"type":"function","function":
    /// {"name":..}}`. Parsed into [`ToolChoice`] by `parse_tool_choice`.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// `-1` means "not set": the server's default reply budget (`sampling.max_new`), NOT
    /// llama.cpp's `n_predict: -1` "until the context is full" — an unbounded reply is what the
    /// default budget exists to prevent.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_tokens: Option<u32>,
    /// OpenAI's rename of `max_tokens`. Preferred when both are present.
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Not in the OpenAI schema; llama.cpp/vLLM/Ollama all accept it and so do we.
    #[serde(default, deserialize_with = "whole_or_absent")]
    pub top_k: Option<i64>,
    #[serde(default, deserialize_with = "minus_one_is_unset")]
    pub seed: Option<u64>,
    /// `"\n"` or `["\n", "END"]`, at most `MAX_STOP_SEQUENCES`.
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// llama.cpp extension (1.0 = off): prompt-seeded over the last `repeat_last_n` tokens.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// llama.cpp extension: how many recent tokens (prompt-seeded) `repeat_penalty` looks back
    /// over (`0` disables `repeat_penalty`; the default is the generator's). A raw value, as `n`
    /// and `top_logprobs`, so a non-integer or out-of-range value is a `400` naming
    /// `repeat_last_n`.
    #[serde(default)]
    pub repeat_last_n: Option<serde_json::Value>,
    /// llama.cpp/vLLM extension (0 = off): drop tokens less likely than `min_p` times the top one.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// OpenAI `logit_bias`: `{"<token id>": bias}`. Kept as the client sent it so a malformed
    /// map is a `400` naming the parameter, not a body-parse failure.
    #[serde(default)]
    pub logit_bias: Option<LogitBiasArg>,
    /// OpenAI `n`: how many choices to return. Only one is supported. A raw value for the same
    /// reason as `logit_bias`; see [`GenParams::from_request`].
    #[serde(default)]
    pub n: Option<serde_json::Value>,
    /// OpenAI `logprobs`: include each generated token's log probability.
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// OpenAI `top_logprobs`: how many most likely alternatives to include per token, up to
    /// `MAX_TOP_LOGPROBS`, which is also what an absent one means with `logprobs: true`. A raw
    /// value, as `n`.
    #[serde(default)]
    pub top_logprobs: Option<serde_json::Value>,
    /// OpenAI `stream_options`; only `include_usage` is read.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// OpenAI `response_format`, as sent; validated into [`GenParams::response_format`], so a
    /// malformed one is a `400` naming the field rather than a body rejection.
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    // The rest are declared only to be refused (see the `unsupported` module).
    #[serde(default)]
    pub functions: Option<serde_json::Value>,
    #[serde(default)]
    pub function_call: Option<serde_json::Value>,
    #[serde(default)]
    pub modalities: Option<serde_json::Value>,
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    #[serde(default)]
    pub web_search_options: Option<serde_json::Value>,
    #[serde(default)]
    pub moderation: Option<serde_json::Value>,
}

/// What the reply must look like — a validated OpenAI `response_format`. `{"type":"text"}`, like an
/// absent field, asks for nothing and never becomes a value.
///
/// Either kind is enforced by grammar: the reply CONTENT is one JSON value and nothing else, so a
/// generator runs it with the model's reasoning off. `json_schema.strict` is accepted and changes
/// nothing: the schema's keywords are enforced either way, and a keyword the grammar engine does
/// not implement is a `400` rather than dropped.
///
/// Also a `400`, for the schema and for each tool's `parameters` alike: a `$ref` that is not a
/// plain local pointer (`#` or `#/…`, no percent-encoding — `#/$defs/…` relative to a tool's
/// own `parameters` works), and any `$id`, `$anchor`, `$dynamicRef`/`$dynamicAnchor` or
/// `$recursiveRef`/`$recursiveAnchor`; a schema nested too deep (counting references followed),
/// with too many references or JSON values, or too many distinct `multipleOf` steps; a step too
/// fine or too large for the engine to match quickly, or two steps anywhere in one schema whose
/// combination would be (checked pairwise whether or not they meet, so a few schemas are refused
/// that could have compiled); and an integer bound the engine's arithmetic cannot hold.
///
/// The grammar is narrower than the schema in one respect, as llama.cpp's is: a number the schema
/// leaves unbounded is limited in magnitude and in fraction digits (infr-llama's
/// `NUMBER_MAX_MAGNITUDE` and `NUMBER_STEP`, in its grammar module), and is not written in exponent
/// form, so a model cannot spin a digit string out to `max_tokens`. Where the schema's own shape
/// prevents that the number stays as the schema bounds it: in subschemas the engine intersects
/// (`allOf`, applicators beside sibling keywords, a property matching a pattern property,
/// definitions referenced from such places), and without the fraction limit where the range is
/// narrower than its step or the schema's own `multipleOf` cannot combine with it. Bounds,
/// `multipleOf`, `const` and `enum` the schema sets itself are kept. Strings, array lengths and
/// nesting are not bounded, as in llama.cpp.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    /// `{"type":"json_object"}`: one JSON object, of any shape.
    JsonObject,
    /// `{"type":"json_schema","json_schema":{"schema":{..}}}` — or llama.cpp's
    /// `{"type":"json_object","schema":{..}}` — one JSON value matching the schema. A
    /// `json_schema` without a schema (or with a `null` one) is any JSON value, the empty schema
    /// `{}`, as OpenAI and llama.cpp read it.
    JsonSchema(serde_json::Value),
}

impl ResponseFormat {
    /// The JSON schema the reply must match.
    pub fn schema(&self) -> serde_json::Value {
        match self {
            Self::JsonObject => serde_json::json!({"type": "object"}),
            Self::JsonSchema(schema) => schema.clone(),
        }
    }

    /// Validate a request's `response_format`: `Ok(None)` for none or `text`, a [`ParamError`]
    /// for a shape or `type` this server does not do.
    fn from_request(v: Option<&serde_json::Value>) -> Result<Option<Self>, ParamError> {
        let bad = |message: String| ParamError {
            param: "response_format",
            message,
        };
        let Some(v) = v.filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let kind = v
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| bad("response_format must be an object with a string `type`".into()))?;
        // An absent or `null` schema is `None`; anything else must be a schema object.
        let schema_at = |v: Option<&serde_json::Value>, path: &str| match v {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(s) if s.is_object() => Ok(Some(s.clone())),
            _ => Err(bad(format!("{path} must be a JSON schema object"))),
        };
        match kind {
            "text" => Ok(None),
            "json_object" => Ok(Some(
                match schema_at(v.get("schema"), "response_format.schema")? {
                    Some(s) => Self::JsonSchema(s),
                    None => Self::JsonObject,
                },
            )),
            "json_schema" => {
                let wrapper = v.get("json_schema").filter(|j| !j.is_null());
                if wrapper.is_some_and(|j| !j.is_object()) {
                    return Err(bad("response_format.json_schema must be an object".into()));
                }
                let schema = schema_at(
                    wrapper.and_then(|j| j.get("schema")),
                    "response_format.json_schema.schema",
                )?;
                Ok(Some(Self::JsonSchema(
                    schema.unwrap_or_else(|| serde_json::json!({})),
                )))
            }
            other => Err(bad(format!(
                "response_format type must be \"text\", \"json_object\" or \"json_schema\", \
                 got {other:?}"
            ))),
        }
    }
}

/// A request's `logit_bias` as the client sent it: the object's entries in order with a repeated
/// key kept (a JSON object map would silently merge it), or the JSON type sent instead of an
/// object. `null` deserializes as an absent field.
#[derive(Debug, Clone)]
pub enum LogitBiasArg {
    /// The object's entries in order, a repeated key kept.
    Entries(Vec<(String, serde_json::Value)>),
    /// Not an object; the JSON type it was, for the `400`.
    NotAnObject(&'static str),
}

impl<'de> Deserialize<'de> for LogitBiasArg {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = LogitBiasArg;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut m: A,
            ) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = m.next_entry::<String, serde_json::Value>()? {
                    entries.push(entry);
                }
                Ok(LogitBiasArg::Entries(entries))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut s: A,
            ) -> Result<Self::Value, A::Error> {
                while s.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(LogitBiasArg::NotAnObject("array"))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("boolean"))
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("number"))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(LogitBiasArg::NotAnObject("string"))
            }
        }
        d.deserialize_any(V)
    }
}

/// OpenAI `stream_options`. With `include_usage`, a streamed reply ends with one extra chunk that
/// carries `usage` and an empty `choices` array, just before `[DONE]`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default, deserialize_with = "null_is_default")]
    pub include_usage: bool,
}

/// A field where `null` means the same as absent.
pub fn null_is_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Option::<T>::deserialize(d).map(Option::unwrap_or_default)
}

/// An optional integer field where `-1` means "not set". llama.cpp-style clients send `-1` for
/// `seed` (random) and `max_tokens` (no explicit budget); refusing it as a negative number would
/// turn those requests into a `400`. Any other negative value is still an error.
pub fn minus_one_is_unset<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: TryFrom<u64>,
{
    use serde::de::Error;
    match integer(d)? {
        None | Some((-1, _)) => Ok(None),
        Some((v, sent)) => u64::try_from(v)
            .ok()
            .and_then(|v| T::try_from(v).ok())
            .map(Some)
            .ok_or_else(|| D::Error::custom(format!("{sent} is out of range (use -1 for unset)"))),
    }
}

/// An optional integer field with no `-1` sentinel.
pub fn whole_or_absent<'de, D>(d: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    integer(d)?
        .map(|(v, sent)| {
            i64::try_from(v).map_err(|_| D::Error::custom(format!("{sent} is out of range")))
        })
        .transpose()
}

/// An optional [`whole`] JSON number, with the number for errors: as parsed, before conversion,
/// which for a float need not be the client's text.
fn integer<'de, D>(d: D) -> Result<Option<(i128, serde_json::Number)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let Some(n) = Option::<serde_json::Number>::deserialize(d)? else {
        return Ok(None);
    };
    match whole(&n) {
        Some(v) => Ok(Some((v, n))),
        None => Err(D::Error::custom(format!("{n} is not an integer"))),
    }
}

/// The integer a JSON number stands for: an integer, or a float with no fraction (`5.0`), which
/// saturates past `i128`. `None` for a number with a fraction.
fn whole(n: &serde_json::Number) -> Option<i128> {
    n.as_i64()
        .map(i128::from)
        .or_else(|| n.as_u64().map(i128::from))
        .or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i128))
}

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
    /// `None` for free text. Not sampling, but the same "what this request asked for" the rest of
    /// this struct carries to the generator.
    pub response_format: Option<ResponseFormat>,
    /// Which client's prefix cache this request may use: the index of the API key it presented,
    /// when `serve.prefix_cache_per_key` is on; otherwise `None`, the one cache every request
    /// shares. An index, never the key, so nothing that logs or reports it can leak the token.
    pub tenant: Option<u32>,
    /// The reply is streamed. A streamed reply drops an incomplete UTF-8 tail the model ends on,
    /// as llama.cpp's does; a non-streamed one returns it as U+FFFD.
    pub stream: bool,
}

/// An OpenAI-shaped 400: `{"error":{"message":..,"type":"invalid_request_error","param":..}}`.
///
/// Also an error a [`ChatGenerator`] returns (as the `anyhow` error) for a request it cannot
/// honour — a `response_format` schema its grammar engine rejects, a constraint its backend cannot
/// apply: the server answers it as this `400` (a terminal error frame when streaming), not a `500`.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamError {
    pub param: &'static str,
    pub message: String,
}

impl std::fmt::Display for ParamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParamError {}

impl ParamError {
    /// A `/v1/completions` prompt that comes to no tokens at all — empty text on a model that adds
    /// no BOS — which leaves the model nothing to continue from.
    pub fn empty_prompt() -> Self {
        Self {
            param: "prompt",
            message: "prompt is empty; send at least one token of text".into(),
        }
    }
}

/// OpenAI's upper bound for `top_logprobs`.
pub const MAX_TOP_LOGPROBS: usize = 20;

/// OpenAI's bound on the number of stop sequences.
const MAX_STOP_SEQUENCES: usize = 4;

/// The longest stop sequence accepted. The matcher compares the reply's tail against each one as
/// it grows, so their length is bounded.
const STOP_SEQUENCE_MAX_BYTES: usize = 4096;

/// Upper bound for `repeat_last_n`, matching llama.cpp's signed 32-bit window size.
const MAX_REPEAT_LAST_N: usize = i32::MAX as usize;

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

        let top_k = parse_top_k(req.top_k)?;

        let stop = parse_stop(req.stop.as_ref())?;

        if let Some(p) = req.repeat_penalty
            && (!p.is_finite() || p <= 0.0 || !(1.0_f32 / p).is_finite())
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
            presence_penalty: rng("presence_penalty", req.presence_penalty, -2.0, 2.0)?,
            frequency_penalty: rng("frequency_penalty", req.frequency_penalty, -2.0, 2.0)?,
            repeat_penalty: req.repeat_penalty,
            repeat_last_n,
            min_p: rng("min_p", req.min_p, 0.0, 1.0)?,
            logit_bias,
            logprobs,
            top_logprobs,
            stop,
            response_format: ResponseFormat::from_request(req.response_format.as_ref())?,
            // Not the request's to say: the handler sets it from the key the request presented.
            tenant: None,
            stream: req.stream,
        })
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
fn parse_top_k(top_k: Option<i64>) -> Result<Option<usize>, ParamError> {
    Ok(match top_k {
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
    let Some(engine) = &entry.engine else {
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

/// An integer count field (`n`, `top_logprobs`, `repeat_last_n`): absent or `null` is `None`,
/// and a whole number is that integer — `1.0` reads as `1`, as OpenAI's own validation reads it.
/// Anything else is a 400 naming `param`, where typing the field as an integer made it a
/// body-parse failure that named nothing.
pub fn whole_number(
    param: &'static str,
    v: Option<&serde_json::Value>,
) -> Result<Option<i64>, ParamError> {
    let Some(v) = v.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    // An integer past `i64` is still a count, and every caller rejects one that large; a float
    // that far out is refused here.
    let float_range = i128::from(i64::MIN)..=i128::from(i64::MAX) + 1;
    v.as_number()
        .and_then(|n| whole(n).filter(|w| !n.is_f64() || float_range.contains(w)))
        .map(|w| Some(i64::try_from(w).unwrap_or(i64::MAX)))
        .ok_or_else(|| ParamError {
            param,
            message: format!("{param} must be an integer, got {v}"),
        })
}

/// OpenAI's bound on a `logit_bias` value, either sign.
const LOGIT_BIAS_MAX_MAGNITUDE: f64 = 100.0;

/// OpenAI `logit_bias` (`{"<token id>": bias}`) as `(id, bias)` pairs sorted by id. Absent or
/// `null` is no bias.
///
/// A key must be the id in canonical decimal (`"5"`, never `"+5"` or `"05"`), and an id may
/// appear once: otherwise several spellings of one token would stack their biases past the
/// validated range.
fn parse_logit_bias(v: Option<&LogitBiasArg>) -> Result<Vec<(u32, f32)>, ParamError> {
    let err = |message: String| ParamError {
        param: "logit_bias",
        message,
    };
    let entries = match v {
        None => return Ok(Vec::new()),
        Some(LogitBiasArg::Entries(e)) => e,
        Some(LogitBiasArg::NotAnObject(t)) => {
            return Err(err(format!(
                "logit_bias must be an object mapping token ids to biases, got a {t}"
            )));
        }
    };
    let mut out = Vec::with_capacity(entries.len());
    for (key, val) in entries {
        let canonical = key.bytes().all(|b| b.is_ascii_digit())
            && (key == "0" || (!key.is_empty() && !key.starts_with('0')));
        let id: u32 = canonical
            .then(|| key.parse().ok())
            .flatten()
            .ok_or_else(|| {
                err(format!(
                    "logit_bias key {key:?} is not a token id (a non-negative integer written \
                     without sign or leading zeros)"
                ))
            })?;
        let bias = val
            .as_f64()
            .ok_or_else(|| err(format!("logit_bias for token {id} must be a number")))?;
        if !(-LOGIT_BIAS_MAX_MAGNITUDE..=LOGIT_BIAS_MAX_MAGNITUDE).contains(&bias) {
            return Err(err(format!(
                "logit_bias for token {id} must be between -{LOGIT_BIAS_MAX_MAGNITUDE} and \
                 {LOGIT_BIAS_MAX_MAGNITUDE}, got {bias}"
            )));
        }
        out.push((id, bias as f32));
    }
    out.sort_by_key(|&(id, _)| id);
    if let Some(w) = out.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(err(format!("logit_bias names token {} twice", w[0].0)));
    }
    Ok(out)
}

/// Parse OpenAI `tool_choice` into a typed [`ToolChoice`]: `"auto"`, `"required"` and `"none"`
/// become the policy variants, and `{"type":"function","function":{"name":N}}` becomes
/// [`ToolChoice::Function`].
///
/// The caller has already handled ABSENT/`null` (that is "no choice" → `None` at the call site).
/// This function is only reached for a PRESENT value, so an unknown string, an object that lacks a
/// usable `function.name`, or any non-string/non-object shape is a MALFORMED request and is a `400`
/// ([`ParamError`]), NOT a silent downgrade to `"auto"`.
pub fn parse_tool_choice(v: &serde_json::Value) -> Result<ToolChoice, ParamError> {
    match v {
        serde_json::Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(ParamError {
                param: "tool_choice",
                message: format!(
                    "tool_choice must be \"auto\"/\"required\"/\"none\" or a function object, \
                     got {other:?}"
                ),
            }),
        },
        serde_json::Value::Object(_) => v
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| ToolChoice::Function(s.to_owned()))
            .ok_or_else(|| ParamError {
                param: "tool_choice",
                message: "tool_choice object must have a non-empty string `function.name`".into(),
            }),
        _ => Err(ParamError {
            param: "tool_choice",
            message: "tool_choice must be \"auto\"/\"required\"/\"none\" or a function object"
                .into(),
        }),
    }
}

/// The request's `tools`, if any, are an array of function tools each with a string
/// `function.name` — the one field every use of a tool reads. A malformed tool is the request's
/// fault, refused here as a `400` naming `tools` rather than failing a grammar build later.
pub fn validate_tools(tools: Option<&serde_json::Value>) -> Result<(), ParamError> {
    let bad = |message: String| ParamError {
        param: "tools",
        message,
    };
    let tools = match tools {
        None | Some(serde_json::Value::Null) => return Ok(()),
        Some(serde_json::Value::Array(a)) => a,
        Some(_) => return Err(bad("tools must be an array".into())),
    };
    for (i, t) in tools.iter().enumerate() {
        if t.get("function")
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .is_none()
        {
            return Err(bad(format!(
                "tools[{i}] has no non-empty string `function.name`"
            )));
        }
    }
    Ok(())
}

/// Cross-check a parsed `tool_choice` against the request's `tools`, which [`parse_tool_choice`]
/// cannot do on its own — it never sees `tools`.
///
/// Without this, both of these would produce ordinary unconstrained assistant text.
/// `OaiRenderer::tool_constraint` returns `Ok(None)` the moment `tools` is absent, without ever
/// looking at `tool_choice`, and `run_chat` reads that `None` as "no constraint wanted":
///
/// - **A forced choice with no `tools`.** `"tool_choice":"required"` and no tools is a request the
///   server cannot honour — there is nothing to call — so it is a 400 rather than a silent
///   downgrade to free text. `"none"` is exempt: it asks for no tool call, which is satisfiable
///   with no tools, and `"auto"` means "your discretion".
/// - **A name that is not in `tools`.** A misspelled function name reached the generator as a
///   forced choice and then vanished. With `tools` present it is worse than nothing: the name
///   filter behind `OaiRenderer::tool_constraint` yields an empty array and
///   `forced_tool_call_grammar` builds `{"anyOf": []}`, a grammar that matches no output at all.
///
/// Same policy as the existing malformed-object 400s: a forced tool call the server cannot deliver
/// is an error, never a quiet fallback to "auto".
pub fn validate_tool_choice(
    tool_choice: Option<&ToolChoice>,
    tools: Option<&serde_json::Value>,
) -> Result<(), ParamError> {
    let forced_name = match tool_choice {
        None | Some(ToolChoice::Auto | ToolChoice::None) => return Ok(()),
        Some(ToolChoice::Required) => None,
        Some(ToolChoice::Function(name)) => Some(name.as_str()),
    };
    // `tools` may be absent, `null`, or an empty array — all "no tools offered".
    let names: Vec<&str> = tools
        .and_then(|t| t.as_array())
        .into_iter()
        .flatten()
        .filter_map(|t| t.get("function")?.get("name")?.as_str())
        .collect();
    if names.is_empty() {
        let label = forced_name.unwrap_or("required");
        return Err(ParamError {
            param: "tool_choice",
            message: format!(
                "tool_choice {label:?} requires a non-empty `tools` array; none was supplied"
            ),
        });
    }
    if let Some(name) = forced_name
        && !names.contains(&name)
    {
        return Err(ParamError {
            param: "tool_choice",
            message: format!(
                "tool_choice {name:?} names no tool in `tools` (have: {})",
                names.join(", ")
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
