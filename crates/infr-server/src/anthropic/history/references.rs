//! `tool_reference` blocks, which a tool search of the client's answers with: the first one
//! naming a tool becomes its definition, where it stands, so that the model reads it without the
//! prompt's start changing.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::unsupported::short_name;

/// The request's tools by name, and which of them have been referenced.
pub(super) struct Catalog<'a> {
    functions: HashMap<&'a str, &'a Value>,
    loaded: HashSet<String>,
}

impl<'a> Catalog<'a> {
    /// Over `tools`, an OpenAI `tools` array. Of two with one name, the first is the one a
    /// reference defines.
    pub(super) fn new(tools: Option<&'a Value>) -> Self {
        let mut functions = HashMap::new();
        for tool in tools.and_then(Value::as_array).into_iter().flatten() {
            let function = &tool["function"];
            if let Some(name) = function["name"].as_str() {
                functions.entry(name).or_insert(function);
            }
        }
        Self {
            functions,
            loaded: HashSet::new(),
        }
    }

    pub(super) fn loaded(self) -> HashSet<String> {
        self.loaded
    }
}

/// References that follow one another, not yet written.
#[derive(Default)]
pub(super) struct References {
    definitions: Vec<String>,
    /// What is said of the others, kept out of the definitions' block: it repeats a name the
    /// client wrote.
    notes: Vec<String>,
}

impl References {
    /// Add the reference to the tool `name`. A tool is defined once: a later reference says
    /// where, so that the history grows with the request's body and not with the definitions'
    /// length. One the request does not declare is said to be unavailable rather than refused:
    /// a client resends the reference in every later turn, also after it has dropped the tool.
    pub(super) fn add(&mut self, name: &str, catalog: &mut Catalog<'_>) {
        let Some(function) = catalog.functions.get(name) else {
            let note = format!("[The tool {:?} is not available.]", short_name(name));
            self.notes.push(note);
            return;
        };
        if catalog.loaded.insert(name.to_owned()) {
            self.definitions.push(definition(function));
        } else {
            let note = format!("[The tool {:?} is defined above.]", short_name(name));
            self.notes.push(note);
        }
    }

    /// Append what was added to `text`, the definitions before the notes, and start over.
    pub(super) fn write_into(&mut self, text: &mut String) {
        let Self {
            definitions,
            mut notes,
        } = std::mem::take(self);
        if !definitions.is_empty() {
            let block = format!("<functions>\n{}\n</functions>", definitions.join("\n"));
            notes.insert(0, block);
        }
        text.push_str(&notes.join("\n"));
    }
}

/// `function` as one line of JSON between `<function>` tags.
fn definition(function: &Value) -> String {
    let mut definition = Map::new();
    for key in ["description", "name", "parameters"] {
        if let Some(value) = function.get(key) {
            definition.insert(key.into(), value.clone());
        }
    }
    // A string of the client's, such as a description, could otherwise close the tags. JSON
    // reads `\/` as `/`.
    let json = Value::Object(definition).to_string().replace("</", "<\\/");
    format!("<function>{json}</function>")
}
