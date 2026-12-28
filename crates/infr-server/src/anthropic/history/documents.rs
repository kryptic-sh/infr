//! `document` and `search_result` blocks as the text the model reads. A document it cannot read
//! is a note and not an error, which would block every later turn.

use serde_json::Value;

use super::{IMAGE_NOTE, kind_of, string_at, text_only};
use crate::unsupported::short_name;

/// What the model reads in place of a document whose source holds no text, a PDF or a URL among
/// them.
const DOCUMENT_NOTE: &str = "[A document was here, which this model cannot read.]";

/// A `document` block: its `title` and `context`, and the text of its source.
///
/// # Errors
///
/// The message naming the field at fault.
pub(super) fn document(block: &Value, path: &str) -> Result<String, String> {
    let mut fields = Vec::new();
    for key in ["title", "context"] {
        if block.get(key).is_some_and(|v| !v.is_null()) {
            fields.push((key, string_at(block, key, path)?));
        }
    }
    let path = format!("{path}.source");
    let source = block
        .get("source")
        .filter(|s| s.is_object())
        .ok_or_else(|| format!("{path}: must be an object"))?;
    let body = match string_at(source, "type", &path)?.as_str() {
        "text" => string_at(source, "data", &path)?,
        "content" => content(source, &path)?,
        _ => DOCUMENT_NOTE.into(),
    };
    Ok(enclose("document", &fields, &body))
}

/// A `search_result` block: its `title`, its `source` and the text of its `content`.
///
/// # Errors
///
/// The message naming the field at fault.
pub(super) fn search_result(block: &Value, path: &str) -> Result<String, String> {
    let fields = [
        ("title", string_at(block, "title", path)?),
        ("source", string_at(block, "source", path)?),
    ];
    let path = format!("{path}.content");
    let content = block
        .get("content")
        .filter(|c| c.is_array())
        .ok_or_else(|| format!("{path}: must be an array of text blocks"))?;
    let body = text_only(content, &path)?;
    Ok(enclose("search_result", &fields, &body))
}

/// The `content` of a document's source: a string, or `text` and `image` blocks.
fn content(source: &Value, path: &str) -> Result<String, String> {
    let path = format!("{path}.content");
    match source.get("content") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(blocks)) => {
            let mut text = String::new();
            for (j, block) in blocks.iter().enumerate() {
                let path = format!("{path}.{j}");
                match kind_of(block, &path)? {
                    "text" => text.push_str(&string_at(block, "text", &path)?),
                    "image" => text.push_str(IMAGE_NOTE),
                    other => {
                        return Err(format!(
                            "{path}: a `{}` block is not supported in a document",
                            short_name(other)
                        ));
                    }
                }
            }
            Ok(text)
        }
        _ => Err(format!(
            "{path}: must be a string or an array of content blocks"
        )),
    }
}

/// `body` between tags, which show where it begins and ends: nothing else parts the blocks of a
/// message.
fn enclose(tag: &str, fields: &[(&str, String)], body: &str) -> String {
    let mut out = format!("<{tag}>\n");
    for (name, value) in fields {
        for part in [name, ": ", value, "\n"] {
            out.push_str(part);
        }
    }
    for part in [body, "\n</", tag, ">"] {
        out.push_str(part);
    }
    out
}
