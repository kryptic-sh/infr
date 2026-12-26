//! `response_format`: the shape the reply must take.

use super::*;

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
    pub(super) fn from_request(v: Option<&serde_json::Value>) -> Result<Option<Self>, ParamError> {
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
