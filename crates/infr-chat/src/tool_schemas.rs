//! The parameter types a request's tools declare, so the tool-call parsers can type what the model
//! wrote against what the client asked for: an XML parameter declared a string stays the literal
//! text, and a markerless JSON object is a call only when it names a declared tool.

use std::collections::{HashMap, HashSet};

use serde_json::Value;

/// How deep schemas may nest, through `$ref`s and combinators, before a type set is given up as
/// empty: a bound on the recursion's stack, not on its work (memoising and the visit budget do that).
const MAX_SCHEMA_DEPTH: usize = 256;

/// How many schema nodes reading one request's tools may visit, across all its tools, before the
/// rest read as empty (undeclared): a backstop against a request whose `$ref`s fan out.
const MAX_SCHEMA_VISITS_PER_REQUEST: usize = 100_000;

/// A set of JSON value kinds a schema admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParamTypes(u8);

impl ParamTypes {
    pub const NONE: Self = Self(0);
    pub const STRING: Self = Self(1);
    pub const NUMBER: Self = Self(1 << 1);
    pub const INTEGER: Self = Self(1 << 2);
    pub const BOOLEAN: Self = Self(1 << 3);
    pub const NULL: Self = Self(1 << 4);
    pub const OBJECT: Self = Self(1 << 5);
    pub const ARRAY: Self = Self(1 << 6);
    pub const ANY: Self = Self(0x7f);

    pub fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn is_only_string(self) -> bool {
        self == Self::STRING
    }

    fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    fn of_type_name(name: &str) -> Self {
        match name {
            "string" => Self::STRING,
            // A `number` schema admits the integers too.
            "number" => Self::NUMBER.union(Self::INTEGER),
            "integer" => Self::INTEGER,
            "boolean" => Self::BOOLEAN,
            "null" => Self::NULL,
            "object" => Self::OBJECT,
            "array" => Self::ARRAY,
            _ => Self::NONE,
        }
    }

    fn of_value(v: &Value) -> Self {
        match v {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(n) if n.is_i64() || n.is_u64() => Self::INTEGER,
            Value::Number(_) => Self::NUMBER,
            Value::String(_) => Self::STRING,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        }
    }

    /// Does `v` have a kind this set declares? Any number matches once `number` or `integer` is
    /// declared, as llama.cpp's `json_number` does.
    pub fn admits(self, v: &Value) -> bool {
        match v {
            Value::Number(_) => self.has(Self::NUMBER) || self.has(Self::INTEGER),
            other => self.has(Self::of_value(other)),
        }
    }
}

/// The tools one request offers: tool name to parameter name to the kinds that parameter admits.
/// Built once per request by [`ToolSchemas::from_tools`]; the types are read the way llama.cpp's
/// `value_types` reads a schema (`type`, `enum`/`const`, `anyOf`/`oneOf` as a union, `allOf` as an
/// intersection, local `$ref`s, and structural keywords where there is no `type`).
#[derive(Clone, Debug, Default)]
pub struct ToolSchemas {
    tools: HashMap<String, HashMap<String, ParamTypes>>,
}

impl ToolSchemas {
    /// Read an OpenAI `tools` array. An entry with no `function.name` is skipped; a tool with no
    /// `parameters` is a name with no declared parameters.
    pub fn from_tools(tools: &Value) -> Self {
        Self::read_tools(tools).0
    }

    /// [`from_tools`](Self::from_tools), also returning how many schema nodes it visited.
    fn read_tools(tools: &Value) -> (Self, usize) {
        let mut out = Self::default();
        let mut visits = 0;
        for tool in tools.as_array().into_iter().flatten() {
            let Some(function) = tool.get("function") else {
                continue;
            };
            let Some(name) = function.get("name").and_then(Value::as_str) else {
                continue;
            };
            let params = function.get("parameters");
            let mut cx = Resolver::new(params.unwrap_or(&Value::Null), visits);
            let types = params
                .and_then(|p| p.get("properties"))
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .map(|(key, schema)| (key.clone(), schema_types(schema, &mut cx, 0)))
                .collect();
            visits = cx.visits;
            out.tools.insert(name.to_owned(), types);
        }
        (out, visits)
    }

    /// Is `name` one of the declared tools?
    pub fn declares(&self, name: &str) -> bool {
        self.tools.contains_key(name)
    }

    /// The bytes of the longest declared name.
    pub fn name_max_bytes(&self) -> usize {
        self.tools.keys().map(String::len).max().unwrap_or(0)
    }

    /// Does a declared tool's name start with `prefix`?
    pub fn declares_prefix(&self, prefix: &str) -> bool {
        self.tools.keys().any(|name| name.starts_with(prefix))
    }

    /// Does `tool` declare any parameters?
    pub fn has_params(&self, tool: &str) -> bool {
        self.tools.get(tool).is_some_and(|p| !p.is_empty())
    }

    /// Is `param` declared for `tool`?
    pub fn declares_param(&self, tool: &str, param: &str) -> bool {
        self.tools.get(tool).is_some_and(|p| p.contains_key(param))
    }

    /// The kinds `param` of `tool` admits, or `None` when the tool or the parameter is not
    /// declared.
    pub fn param_types(&self, tool: &str, param: &str) -> Option<ParamTypes> {
        self.tools.get(tool)?.get(param).copied()
    }
}

/// The state of reading one tool's parameter schemas: the document local `$ref`s point into, and
/// what keeps the read linear.
struct Resolver<'a> {
    root: &'a Value,
    /// The `$ref`s being resolved right now: meeting one again is a cycle.
    seen: HashSet<&'a str>,
    /// Each `$ref`'s resolved set, so a def listed many times is read once.
    memo: HashMap<&'a str, ParamTypes>,
    /// How many times a read was cut short (a cycle, the depth cap, the visit budget). A set
    /// computed while this moved rests on a provisional empty set, so it is not memoised.
    cuts: usize,
    visits: usize,
}

impl<'a> Resolver<'a> {
    /// A reader for `root`, with `visits` nodes already spent by the request's earlier tools.
    fn new(root: &'a Value, visits: usize) -> Self {
        Self {
            root,
            seen: HashSet::new(),
            memo: HashMap::new(),
            cuts: 0,
            visits,
        }
    }
}

/// The kinds the local `$ref` `reference` admits: empty for one this document cannot resolve and
/// for a cycle.
fn resolve_ref<'a>(reference: &'a str, cx: &mut Resolver<'a>, depth: usize) -> ParamTypes {
    if let Some(&known) = cx.memo.get(reference) {
        return known;
    }
    let Some(target) = reference.strip_prefix('#').and_then(|p| cx.root.pointer(p)) else {
        return ParamTypes::NONE;
    };
    if !cx.seen.insert(reference) {
        cx.cuts += 1;
        return ParamTypes::NONE;
    }
    let cuts = cx.cuts;
    let resolved = schema_types(target, cx, depth + 1);
    cx.seen.remove(reference);
    if cx.cuts == cuts {
        cx.memo.insert(reference, resolved);
    }
    resolved
}

/// The kinds `schema` admits.
fn schema_types<'a>(schema: &'a Value, cx: &mut Resolver<'a>, depth: usize) -> ParamTypes {
    if cx.visits >= MAX_SCHEMA_VISITS_PER_REQUEST {
        cx.cuts += 1;
        return ParamTypes::NONE;
    }
    cx.visits += 1;
    let Some(obj) = schema.as_object() else {
        // `true` admits anything; `false` and non-schemas nothing.
        return if schema == &Value::Bool(true) {
            ParamTypes::ANY
        } else {
            ParamTypes::NONE
        };
    };
    if depth > MAX_SCHEMA_DEPTH {
        cx.cuts += 1;
        return ParamTypes::NONE;
    }
    let mut types = ParamTypes::ANY;
    let mut constrained = false;
    if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
        constrained = true;
        types = resolve_ref(reference, cx, depth);
    }
    match obj.get("type") {
        Some(Value::String(t)) => {
            constrained = true;
            types = types.intersect(ParamTypes::of_type_name(t));
        }
        Some(Value::Array(ts)) => {
            constrained = true;
            let union = ts
                .iter()
                .filter_map(Value::as_str)
                .fold(ParamTypes::NONE, |acc, t| {
                    acc.union(ParamTypes::of_type_name(t))
                });
            types = types.intersect(union);
        }
        _ => {}
    }
    if let Some(Value::Array(values)) = obj.get("enum") {
        constrained = true;
        let union = values.iter().fold(ParamTypes::NONE, |acc, v| {
            acc.union(ParamTypes::of_value(v))
        });
        types = types.intersect(union);
    }
    if let Some(value) = obj.get("const") {
        constrained = true;
        types = types.intersect(ParamTypes::of_value(value));
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(alts)) = obj.get(key) {
            constrained = true;
            let union = alts.iter().fold(ParamTypes::NONE, |acc, alt| {
                acc.union(schema_types(alt, cx, depth + 1))
            });
            types = types.intersect(union);
        }
    }
    if let Some(Value::Array(parts)) = obj.get("allOf") {
        constrained = true;
        for part in parts {
            types = types.intersect(schema_types(part, cx, depth + 1));
        }
    }
    if constrained {
        return types;
    }
    let has = |keys: &[&str]| keys.iter().any(|k| obj.contains_key(*k));
    if has(&["properties", "required", "additionalProperties"]) {
        ParamTypes::OBJECT
    } else if has(&["items", "prefixItems", "minItems", "maxItems"]) {
        ParamTypes::ARRAY
    } else if has(&["minLength", "maxLength", "pattern", "format"]) {
        ParamTypes::STRING
    } else if has(&[
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ]) {
        ParamTypes::NUMBER.union(ParamTypes::INTEGER)
    } else {
        ParamTypes::ANY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn types_of(schema: Value) -> ParamTypes {
        let tools = json!([{"type": "function", "function": {
            "name": "t",
            "parameters": {
                "type": "object",
                "properties": {"p": schema},
                "$defs": {
                    "s": {"type": "string"},
                    "loop": {"$ref": "#/$defs/loop"},
                },
            },
        }}]);
        ToolSchemas::from_tools(&tools)
            .param_types("t", "p")
            .unwrap()
    }

    #[test]
    fn a_type_string_or_array_names_the_kinds() {
        assert!(types_of(json!({"type": "string"})).is_only_string());
        let t = types_of(json!({"type": ["string", "null"]}));
        assert!(t.has(ParamTypes::STRING) && t.has(ParamTypes::NULL) && !t.is_only_string());
    }

    #[test]
    fn a_ref_into_defs_is_resolved() {
        assert!(types_of(json!({"$ref": "#/$defs/s"})).is_only_string());
    }

    #[test]
    fn a_ref_cycle_is_an_empty_set() {
        assert!(types_of(json!({"$ref": "#/$defs/loop"})).is_empty());
    }

    /// A chain of defs, each `anyOf`-listing the next one many times, is read once per def, not
    /// once per path: a few KB of `tools` must not cost exponential time on every request.
    #[test]
    fn a_fanning_out_ref_chain_is_read_once_per_def() {
        const DEFS: usize = 16;
        const FAN: usize = 10;
        let mut defs = serde_json::Map::new();
        for i in 0..DEFS - 1 {
            let next = json!({"$ref": format!("#/$defs/d{}", i + 1)});
            defs.insert(format!("d{i}"), json!({"anyOf": vec![next; FAN]}));
        }
        defs.insert(format!("d{}", DEFS - 1), json!({"type": "string"}));
        let root = json!({"$defs": defs});
        let mut cx = Resolver::new(&root, 0);
        let start = json!({"$ref": "#/$defs/d0"});
        let types = schema_types(&start, &mut cx, 0);
        assert!(types.is_only_string(), "{types:?}");
        assert!(cx.visits < 1000, "{} schema nodes visited", cx.visits);
    }

    /// A set computed while a cycle was cut is not memoised as final: `b` is read first as part of
    /// `a`, where its reference back to `a` is cut, and it must still resolve to `string` when
    /// asked for on its own.
    #[test]
    fn a_cycle_does_not_poison_the_memo_of_a_def_inside_it() {
        let root = json!({"$defs": {
            "a": {"anyOf": [{"$ref": "#/$defs/b"}, {"type": "string"}]},
            "b": {"$ref": "#/$defs/a"},
        }});
        let mut cx = Resolver::new(&root, 0);
        let (ref_a, ref_b) = (json!({"$ref": "#/$defs/a"}), json!({"$ref": "#/$defs/b"}));
        let a = schema_types(&ref_a, &mut cx, 0);
        let b = schema_types(&ref_b, &mut cx, 0);
        assert!(a.is_only_string() && b.is_only_string(), "{a:?} {b:?}");
    }

    /// The visit budget is one per request: many tools whose cyclic fan-out is never memoised
    /// together spend it once. Each def also admits a string, so the first tool, which is read
    /// before the budget runs out, resolves to a string, while the last, read after, is the empty
    /// set (undeclared) that a budget of its own would not have left it.
    #[test]
    fn many_cyclic_fan_out_tools_share_one_visit_budget() {
        const DEFS: usize = 8;
        const FAN: usize = 10;
        const TOOLS: usize = 50;
        let mut defs = serde_json::Map::new();
        for i in 0..DEFS {
            let next = json!({"$ref": format!("#/$defs/d{}", (i + 1) % DEFS)});
            let this = json!({"$ref": format!("#/$defs/d{i}")});
            let mut alts = vec![json!({"type": "string"})];
            alts.extend((0..FAN).flat_map(|_| [this.clone(), next.clone()]));
            defs.insert(format!("d{i}"), json!({"anyOf": alts}));
        }
        let tools: Vec<Value> = (0..TOOLS)
            .map(|t| {
                json!({"type": "function", "function": {
                    "name": format!("t{t}"),
                    "parameters": {"$defs": defs, "properties": {"p": {"$ref": "#/$defs/d0"}}},
                }})
            })
            .collect();
        let (schemas, visits) = ToolSchemas::read_tools(&json!(tools));
        assert_eq!(visits, MAX_SCHEMA_VISITS_PER_REQUEST);
        let first = schemas.param_types("t0", "p").expect("t0 is declared");
        assert!(first.is_only_string(), "{first:?}");
        let last = schemas
            .param_types(&format!("t{}", TOOLS - 1), "p")
            .expect("the last tool's parameter is recorded");
        assert!(last.is_empty(), "{last:?}");
    }

    #[test]
    fn an_unresolvable_ref_is_an_empty_set() {
        assert!(types_of(json!({"$ref": "#/$defs/missing"})).is_empty());
        assert!(types_of(json!({"$ref": "https://example.com/s.json"})).is_empty());
    }

    #[test]
    fn a_non_integral_number_is_admitted_by_an_integer_declaration() {
        let t = types_of(json!({"type": ["string", "integer"]}));
        assert!(t.admits(&json!(1.5)) && t.admits(&json!(2)));
        assert!(!t.admits(&json!(true)));
    }

    #[test]
    fn all_of_intersects_and_any_of_unions() {
        let t = types_of(json!({"allOf": [{"type": ["string", "number"]}, {"type": "number"}]}));
        assert!(t.has(ParamTypes::NUMBER) && !t.has(ParamTypes::STRING));
        let t = types_of(json!({"anyOf": [{"type": "string"}, {"type": "null"}]}));
        assert!(t.has(ParamTypes::STRING) && t.has(ParamTypes::NULL) && !t.has(ParamTypes::NUMBER));
    }

    #[test]
    fn enum_and_const_take_their_values_kinds() {
        let t = types_of(json!({"enum": ["a", 1, null]}));
        assert!(t.has(ParamTypes::STRING) && t.has(ParamTypes::INTEGER) && t.has(ParamTypes::NULL));
        assert!(!t.has(ParamTypes::BOOLEAN));
        assert!(types_of(json!({"const": true})) == ParamTypes::BOOLEAN);
    }

    #[test]
    fn no_type_is_read_from_structural_keywords() {
        assert!(types_of(json!({"properties": {}})) == ParamTypes::OBJECT);
        assert!(types_of(json!({"items": {}})) == ParamTypes::ARRAY);
        assert!(types_of(json!({"maxLength": 3})).is_only_string());
        assert!(types_of(json!({})) == ParamTypes::ANY);
    }

    #[test]
    fn a_tool_without_parameters_is_declared_with_none() {
        let tools = json!([
            {"type": "function", "function": {"name": "ping"}},
            {"type": "function", "function": {
                "name": "empty",
                "parameters": {"type": "object", "properties": {}},
            }},
            {"type": "function", "function": {
                "name": "write",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            }},
            {"type": "x"},
        ]);
        let schemas = ToolSchemas::from_tools(&tools);
        assert!(schemas.declares("ping") && !schemas.declares("pong"));
        assert!(!schemas.has_params("ping") && !schemas.has_params("pong"));
        assert!(!schemas.declares_param("ping", "a"));
        assert!(schemas.param_types("ping", "a").is_none());

        assert!(schemas.declares("empty") && !schemas.has_params("empty"));
        assert!(!schemas.declares_param("empty", "a"));

        assert!(schemas.has_params("write"));
        assert!(schemas.declares_param("write", "path"));
        assert!(!schemas.declares_param("write", "other"));
    }
}
