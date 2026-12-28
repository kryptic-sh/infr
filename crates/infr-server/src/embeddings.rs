//! `POST /v1/embeddings` — the OpenAI-compatible embeddings endpoint.

use super::*;

/// Route path for OpenAI-compatible sequence embeddings.
pub const EMBEDDINGS_PATH: &str = "/v1/embeddings";

const INPUT: &str = "input";

const ENDPOINT: Endpoint = Endpoint {
    route: EMBEDDINGS_PATH,
    input: INPUT,
    new_id: || make_id().replacen("chatcmpl-", "embd-", 1),
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    #[serde(default, deserialize_with = "null_is_default")]
    model: String,
    #[serde(default)]
    input: serde_json::Value,
    #[serde(default)]
    encoding_format: Option<serde_json::Value>,
    #[serde(default)]
    dimensions: Option<serde_json::Value>,
    #[serde(default)]
    #[expect(
        dead_code,
        reason = "accepted for OpenAI API compatibility and ignored"
    )]
    user: Option<serde_json::Value>,
}

struct EmbeddingPrompt {
    inputs: Vec<EmbeddingInput>,
    dimensions: Option<usize>,
}

impl Prompt for EmbeddingPrompt {
    type Ready = PreparedRequest;

    fn size(&self) -> (usize, usize) {
        let chars = self
            .inputs
            .iter()
            .map(|item| match item {
                EmbeddingInput::Text(s) => s.len(),
                EmbeddingInput::Tokens(ids) => ids.len(),
            })
            .sum();
        (self.inputs.len(), chars)
    }

    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        _params: &GenParams,
    ) -> anyhow::Result<Option<Counted<PreparedRequest>>> {
        Ok(engine
            .prepare_embeddings(&self.inputs, self.dimensions)?
            .map(|p| Counted {
                tokens: p.prompt_tokens,
                max: p.context_length,
                ignored_fields: p.ignored_fields.clone(),
                ready: p,
            }))
    }
}

#[derive(Serialize)]
struct EmbeddingResponse {
    object: &'static str,
    data: Vec<EmbeddingDatum>,
    model: String,
    usage: EmbeddingUsage,
}

#[derive(Serialize)]
struct EmbeddingDatum {
    object: &'static str,
    index: usize,
    embedding: EmbeddingValue,
}

#[derive(Serialize)]
#[serde(untagged)]
enum EmbeddingValue {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbeddingUsage {
    prompt_tokens: u32,
    total_tokens: u32,
}

fn bad_input(message: impl Into<String>) -> ParamError {
    ParamError {
        param: INPUT,
        message: message.into(),
    }
}

fn parse_token_array(arr: &[serde_json::Value]) -> Result<Vec<u32>, ParamError> {
    if arr.is_empty() {
        return Err(bad_input("input token array must not be empty"));
    }
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        let n = v
            .as_u64()
            .ok_or_else(|| bad_input("input token IDs must be non-negative integers"))?;
        let id = u32::try_from(n)
            .map_err(|_| bad_input(format!("input token ID {n} exceeds u32::MAX")))?;
        ids.push(id);
    }
    Ok(ids)
}

fn parse_input(v: &serde_json::Value) -> Result<Vec<EmbeddingInput>, ParamError> {
    match v {
        serde_json::Value::String(s) => {
            if s.is_empty() {
                return Err(bad_input("input must not be empty"));
            }
            Ok(vec![EmbeddingInput::Text(s.clone())])
        }
        serde_json::Value::Array(arr) => {
            let Some(first) = arr.first() else {
                return Err(bad_input("input array must not be empty"));
            };
            match first {
                serde_json::Value::String(_) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item
                            .as_str()
                            .ok_or_else(|| bad_input("input array elements must all be strings"))?;
                        if s.is_empty() {
                            return Err(bad_input("input strings must not be empty"));
                        }
                        out.push(EmbeddingInput::Text(s.to_owned()));
                    }
                    Ok(out)
                }
                serde_json::Value::Number(_) => {
                    Ok(vec![EmbeddingInput::Tokens(parse_token_array(arr)?)])
                }
                serde_json::Value::Array(_) => {
                    let mut out = Vec::with_capacity(arr.len());
                    for item in arr {
                        let sub = item.as_array().ok_or_else(|| {
                            bad_input("input array elements must all be arrays of token IDs")
                        })?;
                        out.push(EmbeddingInput::Tokens(parse_token_array(sub)?));
                    }
                    Ok(out)
                }
                _ => Err(bad_input(
                    "input must be a non-empty string, array of strings, or array of token IDs",
                )),
            }
        }
        _ => Err(bad_input(
            "input is required and must be a non-empty string, array of strings, or array of \
             token IDs",
        )),
    }
}

fn parse_encoding_format(v: Option<&serde_json::Value>) -> Result<EncodingFormat, ParamError> {
    match v {
        None | Some(serde_json::Value::Null) => Ok(EncodingFormat::Float),
        Some(serde_json::Value::String(s)) if s == "float" => Ok(EncodingFormat::Float),
        Some(serde_json::Value::String(s)) if s == "base64" => Ok(EncodingFormat::Base64),
        Some(_) => Err(ParamError {
            param: "encoding_format",
            message: "encoding_format must be \"float\" or \"base64\"".into(),
        }),
    }
}

fn parse_dimensions(v: Option<&serde_json::Value>) -> Result<Option<usize>, ParamError> {
    let Some(n) = whole_number("dimensions", v)? else {
        return Ok(None);
    };
    if n <= 0 {
        return Err(ParamError {
            param: "dimensions",
            message: format!("dimensions must be a positive integer, got {n}"),
        });
    }
    usize::try_from(n).map(Some).map_err(|_| ParamError {
        param: "dimensions",
        message: format!("dimensions {n} is too large"),
    })
}

fn parse(
    req: &EmbeddingRequest,
) -> Result<(GenParams, (EmbeddingPrompt, EncodingFormat)), Failure> {
    let encoding_format = parse_encoding_format(req.encoding_format.as_ref())?;
    let dimensions = parse_dimensions(req.dimensions.as_ref())?;
    let inputs = parse_input(&req.input)?;
    Ok((
        GenParams::default(),
        (EmbeddingPrompt { inputs, dimensions }, encoding_format),
    ))
}

fn encode_f32_le_base64(vec: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &x in vec {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    crate::responses::encode_base64_into(&bytes, &mut out);
    out
}

/// Bearer auth for this route is [`require_auth`], layered in front of it by [`build_router`].
pub async fn embeddings_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<EmbeddingRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(j) => j,
        Err(e) => return openai_response(&refuse_body(&state, ENDPOINT.route, e)),
    };
    let asked = Asked {
        model: &req.model,
        stream: false,
        stream_options: None,
    };
    let parsed = parse(&req).map(|(params, (prompt, fmt))| {
        (
            params,
            PromptWithFormat {
                prompt,
                encoding_format: fmt,
            },
        )
    });
    let admitted = match admit(&state, &headers, ENDPOINT, asked, parsed).await {
        Ok(admitted) => admitted,
        Err(failure) => return openai_response(&failure),
    };
    let Admitted {
        entry,
        ctx,
        params,
        prompt:
            PromptWithFormat {
                prompt: EmbeddingPrompt { inputs, dimensions },
                encoding_format,
            },
        ready,
        ..
    } = admitted;

    let tally = ReqTally::new();
    let ran = run_unary(&entry, &ctx, INPUT, move |engine, cancel| match ready {
        Some(p) => engine.embed_prepared(p, &inputs, dimensions, &params, cancel),
        None => engine.embed(&inputs, dimensions, &params, cancel),
    })
    .await;

    let outcome = match ran {
        Ok((outcome, _deadline_hit)) => outcome,
        Err(failure) => return openai_response(&failure),
    };

    ctx.settle(
        &tally,
        ChatOutcome {
            prompt_tokens: outcome.prompt_tokens,
            completion_tokens: 0,
            cached_tokens: outcome.cached_tokens,
            reasoning_tokens: 0,
            finish: Finish::Stop,
            first_token: None,
        },
        Finish::Stop,
    );

    let data = outcome
        .vectors
        .into_iter()
        .map(|v| EmbeddingDatum {
            object: "embedding",
            index: v.index,
            embedding: match encoding_format {
                EncodingFormat::Float => EmbeddingValue::Float(v.vector),
                EncodingFormat::Base64 => EmbeddingValue::Base64(encode_f32_le_base64(&v.vector)),
            },
        })
        .collect();

    Json(EmbeddingResponse {
        object: "list",
        data,
        model: ctx.model_id,
        usage: EmbeddingUsage {
            prompt_tokens: outcome.prompt_tokens,
            total_tokens: outcome.prompt_tokens,
        },
    })
    .into_response()
}

struct PromptWithFormat {
    prompt: EmbeddingPrompt,
    encoding_format: EncodingFormat,
}

impl Prompt for PromptWithFormat {
    type Ready = PreparedRequest;

    fn size(&self) -> (usize, usize) {
        self.prompt.size()
    }

    fn prepare(
        &self,
        engine: &dyn ChatGenerator,
        params: &GenParams,
    ) -> anyhow::Result<Option<Counted<PreparedRequest>>> {
        self.prompt.prepare(engine, params)
    }
}
