//! Parsing model OUTPUT back into structured pieces — channel splitting (reasoning vs answer)
//! and `<|tool_call>…<tool_call|>` block parsing. Pure logic, no IO.
//!
//! Reference for the Gemma 4 pipe-marker dialect: llama.cpp's `common/parsers/gemma4.cpp` (the
//! grammar) and `gemma4_to_json` in `common/chat-peg-parser.cpp` (how its tree becomes JSON).

use serde_json::Value;

use crate::tool_schemas::{ParamTypes, ToolSchemas};

// ---------------------------------------------------------------------------
// Channel splitting
// ---------------------------------------------------------------------------

/// The marker that begins the final-answer channel.
const FINAL_MARK: &str = "<channel|>";

/// All marker substrings that should be stripped when cleaning channel text.
const MARKERS: &[&str] = &[
    "<|channel>thought",
    "<|channel|>thought",
    "<|channel>",
    "<channel|>",
    "<|channel|>",
];

fn strip_markers(s: &str) -> String {
    let mut out = s.to_owned();
    for m in MARKERS {
        out = out.replace(m, "");
    }
    // Trim leading newlines / whitespace (mirrors Python lstrip("\n").strip())
    out.trim_start_matches('\n').trim().to_owned()
}

/// Split cumulative model output into `(reasoning, content)`.
///
/// Reasoning = text before `<channel|>` (markers stripped).
/// Content   = text after  `<channel|>` (markers stripped).
/// If the marker is absent, reasoning = full stripped text, content = `""`.
pub fn split_channels(full: &str) -> (String, String) {
    if let Some(idx) = full.find(FINAL_MARK) {
        let head = &full[..idx];
        let tail = &full[idx + FINAL_MARK.len()..];
        (strip_markers(head), strip_markers(tail))
    } else {
        (strip_markers(full), String::new())
    }
}

// ---------------------------------------------------------------------------
// Tool-call parsing
// ---------------------------------------------------------------------------

/// One parsed tool invocation from the model's `<|tool_call>…<tool_call|>` block.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
    /// The OpenAI `tool_calls[].id` this call was replayed with, handed to the chat template so
    /// templates that pair a call with its `tool` result by id (and Mistral's, which refuses a
    /// call without one) render it. `None` for calls parsed out of fresh model output: the server
    /// assigns those their wire id.
    pub id: Option<String>,
}

// Regex-free: scan for literal open/close delimiters.
pub(crate) const TC_OPEN: &str = "<|tool_call>";
pub(crate) const TC_CLOSE: &str = "<tool_call|>";
/// Gemma 4's string delimiter. What lies between two of them is the string, verbatim: no escape
/// is decoded and a `"` is just a character.
const STR_DELIM: &str = "<|\"|>";

/// Byte index of the `<tool_call|>` that closes the pipe-marker block whose body starts at
/// `body_start`: the first one outside a [`STR_DELIM`]-quoted string, so a string may hold the
/// closing marker. A delimiter that is never closed leaves no such marker; the block then ends
/// at the first plain `<tool_call|>`, where [`parse_value`] refuses it, so one missing delimiter
/// costs that block its call and not the calls after it. `None` when there is no
/// `<tool_call|>` at all.
pub(crate) fn pipe_block_end(text: &str, body_start: usize) -> Option<usize> {
    PipeEnd::new(body_start).advance(text, true)
}

/// [`pipe_block_end`] as an incremental scan over an append-only buffer, so a stream can wait on
/// a block's closer without rescanning the block on every push. It is the one statement of the
/// rule: `pipe_block_end` runs it over the whole text.
pub(crate) struct PipeEnd {
    pos: usize,
    in_string: bool,
    /// The first `<tool_call|>` seen, in a string or not: where the block ends when no string
    /// ever closes.
    plain: Option<usize>,
}

impl PipeEnd {
    pub(crate) fn new(body_start: usize) -> Self {
        Self {
            pos: body_start,
            in_string: false,
            plain: None,
        }
    }

    /// Scan what has arrived since the last call and return the `<tool_call|>` that closes the
    /// block, if it is settled. While `complete` is false the scan stops short of the last
    /// closer's length, so a marker split across pushes is read whole; `complete` (the text
    /// is all there will be) scans to the end and falls back to the first plain closer.
    pub(crate) fn advance(&mut self, text: &str, complete: bool) -> Option<usize> {
        let bytes = text.as_bytes();
        // Every delimiter toggles, even inside a JSON-quoted key or value: llama.cpp's grammar
        // consumes `<|"|>` as a token wherever it appears (`common/parsers/gemma4.cpp`), and it has
        // no JSON-quote string at all, so there is no quoted context to exempt.
        while self.pos < bytes.len() {
            let rest = &bytes[self.pos..];
            if !complete && rest.len() < TC_CLOSE.len() {
                break;
            }
            if rest.starts_with(STR_DELIM.as_bytes()) {
                self.in_string = !self.in_string;
                self.pos += STR_DELIM.len();
            } else if rest.starts_with(TC_CLOSE.as_bytes()) {
                self.plain.get_or_insert(self.pos);
                if !self.in_string {
                    return Some(self.pos);
                }
                self.pos += 1;
            } else {
                self.pos += 1;
            }
        }
        if complete {
            self.plain
        } else {
            None
        }
    }
}

/// Read exactly 4 hex digits from `s` at `i` into a code point; `None` if fewer than 4 remain or a
/// digit is non-hex.
fn read_hex4(s: &[u8], i: usize) -> Option<u32> {
    if i + 4 > s.len() {
        return None;
    }
    let mut v = 0u32;
    for k in 0..4 {
        v = v * 16 + (s[i + k] as char).to_digit(16)?;
    }
    Some(v)
}

/// [`remove_spans_traced`] on plain text, for the tests.
#[cfg(test)]
fn remove_spans(text: &str, spans: Vec<(usize, usize)>) -> String {
    remove_spans_traced(text, &(), spans).text
}

/// Remove the given byte `spans` (non-overlapping, on char boundaries) from `text` — the shared
/// removal machinery both tool-call parsers use — carrying `origin` along for the bytes that
/// survive. Where a removed span sat between whitespace on both sides, one gap survives, not two:
/// the side holding a line break (the longer, if both do), so a call on its own line vanishes
/// without joining the paragraphs around it, and otherwise a single space, so an inline call
/// leaves one.
fn remove_spans_traced<O: Trace>(
    text: &str,
    origin: &O,
    mut spans: Vec<(usize, usize)>,
) -> Traced<O> {
    spans.sort_unstable_by_key(|&(start, _)| start);
    let mut out = Traced::<O>::default();
    let mut from = 0;
    for (start, end) in spans {
        out.push_from(text, origin, from..start);
        from = end;
        // Whitespace on one side only is the gap itself, and stays.
        let after = &text[end..];
        let right = &after[..after.len() - after.trim_start().len()];
        let left_len = out.text.len() - out.text.trim_end().len();
        if left_len == 0 || right.is_empty() {
            continue;
        }
        let left_nl = out.text[out.text.len() - left_len..].contains('\n');
        let right_nl = right.contains('\n');
        let keep_left = match (left_nl, right_nl) {
            (true, false) => true,
            (false, true) => false,
            (true, true) => left_len >= right.len(),
            (false, false) => {
                out.truncate(out.text.len() - left_len);
                out.push_synthetic(' ');
                true
            }
        };
        if keep_left {
            from += right.len();
        } else {
            out.truncate(out.text.len() - left_len);
        }
    }
    out.push_from(text, origin, from..text.len());
    out
}

/// Where the bytes a parser keeps came from in its input. The parsers are written once, generic
/// over this: [`Origins`] records it, for a caller that must tell which of the model's tokens
/// survived into the content left around parsed calls; `()` records nothing, so a caller that
/// does not need it pays nothing.
pub(crate) trait Trace: Default {
    /// The trace of an input: every byte is its own origin.
    fn identity(len: usize) -> Self;
    /// Append the trace of `src`'s bytes in `range`.
    fn copy(&mut self, src: &Self, range: std::ops::Range<usize>);
    fn truncate(&mut self, len: usize);
    /// Append `len` bytes the parser wrote itself.
    fn synthetic(&mut self, len: usize);
}

impl Trace for () {
    fn identity(_: usize) -> Self {}
    fn copy(&mut self, _: &Self, _: std::ops::Range<usize>) {}
    fn truncate(&mut self, _: usize) {}
    fn synthetic(&mut self, _: usize) {}
}

/// Each output byte's input byte, `None` for one the parser wrote itself.
pub(crate) type Origins = Vec<Option<usize>>;

impl Trace for Origins {
    fn identity(len: usize) -> Self {
        (0..len).map(Some).collect()
    }
    fn copy(&mut self, src: &Self, range: std::ops::Range<usize>) {
        self.extend_from_slice(&src[range]);
    }
    fn truncate(&mut self, len: usize) {
        Vec::truncate(self, len);
    }
    fn synthetic(&mut self, len: usize) {
        self.extend(std::iter::repeat_n(None, len));
    }
}

/// Text a parser produced, with its [`Trace`].
#[derive(Default)]
pub(crate) struct Traced<O> {
    pub(crate) text: String,
    pub(crate) origin: O,
}

impl<O: Trace> Traced<O> {
    fn push_from(&mut self, text: &str, origin: &O, range: std::ops::Range<usize>) {
        self.text.push_str(&text[range.clone()]);
        self.origin.copy(origin, range);
    }

    fn truncate(&mut self, len: usize) {
        self.text.truncate(len);
        self.origin.truncate(len);
    }

    fn push_synthetic(&mut self, c: char) {
        self.text.push(c);
        self.origin.synthetic(c.len_utf8());
    }
}

/// Hard ceiling on `{`/`[` nesting in [`parse_value`].
///
/// This parser runs on model OUTPUT, and in `infr serve` that output is steerable by whoever
/// sent the request — "reply with `<|tool_call>call:x{a:{a:{a:…`" is enough. Without a ceiling
/// each `{` costs the attacker one byte and us one stack frame, so a single HTTP request
/// stack-overflows the server process (SIGSEGV, not a catchable panic — every other in-flight
/// request dies with it). 64 is far above any real tool schema, whose arguments are one or two
/// levels of object/array; legitimate calls never reach it.
const MAX_VALUE_DEPTH: usize = 64;

/// Index of the next non-whitespace byte at or after `i` (or `s.len()`). Used both to enter a value
/// and to look ahead at one without committing to parsing it.
fn skip_ws(s: &[u8], mut i: usize) -> usize {
    while i < s.len() && matches!(s[i], b' ' | b'\n' | b'\t' | b'\r') {
        i += 1;
    }
    i
}

/// The raw text of the [`STR_DELIM`] string opening at `i`, and the index after its closing
/// delimiter; `None` if it is never closed. Always advances past both delimiters.
fn read_delimited(s: &[u8], i: usize) -> Option<(String, usize)> {
    let start = i + STR_DELIM.len();
    let len = s[start..]
        .windows(STR_DELIM.len())
        .position(|w| w == STR_DELIM.as_bytes())?;
    let text = String::from_utf8_lossy(&s[start..start + len]).into_owned();
    Some((text, start + len + STR_DELIM.len()))
}

/// Recursive-descent value parser for the pipe-marker dialect's arguments.
///
/// A [`STR_DELIM`] string is read raw up to the next delimiter (llama.cpp's `gemma4-string`), so
/// quotes and backslashes in it are literal. A JSON-quoted string stays accepted, with its
/// escapes, for output that quotes the JSON way; llama.cpp has no such leniency.
///
/// Returns `None` in exactly three cases: nesting would exceed [`MAX_VALUE_DEPTH`], the value
/// position holds a byte that cannot begin one (`,`, `}`, `]`), or a [`STR_DELIM`] string (value
/// or object key) has no closing delimiter. `None` propagates all the way out, so the caller
/// drops the WHOLE call rather than acting on a partial one.
///
/// Everything else stays lenient-by-design — missing JSON quotes, unterminated JSON-quoted
/// strings and an input that simply runs out all yield a best-effort `Value`, which callers rely
/// on.
///
/// The delimiter rejection is not merely strictness, and it is why the degradation could NOT be
/// "return `Value::Null` in place and stop consuming": both container arms loop until they reach
/// their closing bracket, so a value that returns WITHOUT advancing `i` leaves the loop on the
/// same byte forever, pushing values until the process dies. That is reachable from model output
/// (`{a:[}]}` is enough), so it is a hang and an unbounded allocation, not a parse quirk.
/// Propagating `None` is the only exit that terminates every loop.
///
/// A VALUELESS OBJECT ENTRY never reaches here: the object arm looks ahead past the colon and, on
/// finding a `,` or `}`, drops that one entry and carries on. `{a:,b:1}` is `{"b": 1}`, not a
/// dropped call — one malformed pair must not cost the pairs that parsed. So the `,`/`}` half of
/// the rejection above is reachable only from an ARRAY (`[}]`) or the top level, where there is no
/// entry to drop and no way to make progress.
fn parse_value(s: &[u8], mut i: usize, depth: usize) -> Option<(Value, usize)> {
    i = skip_ws(s, i);
    if i >= s.len() {
        return Some((Value::Null, i));
    }
    // A closing delimiter is not a value. Returning a successful empty bareword without consuming
    // it leaves the surrounding container loop on the same byte forever.
    if matches!(s[i], b',' | b'}' | b']') {
        return None;
    }
    if s[i..].starts_with(STR_DELIM.as_bytes()) {
        let (text, end) = read_delimited(s, i)?;
        return Some((Value::String(text), end));
    }
    // Refuse before descending into a container, so the frame budget is checked once per level.
    if matches!(s[i], b'{' | b'[') && depth >= MAX_VALUE_DEPTH {
        return None;
    }
    match s[i] {
        b'{' => {
            i += 1;
            let mut obj = serde_json::Map::new();
            loop {
                // skip whitespace and commas
                while i < s.len() && matches!(s[i], b' ' | b'\n' | b'\t' | b'\r' | b',') {
                    i += 1;
                }
                if i >= s.len() || s[i] == b'}' {
                    if i < s.len() {
                        i += 1;
                    }
                    return Some((Value::Object(obj), i));
                }
                // Find the `key:` separator, bounded by this object's own punctuation.
                //
                // An unbounded `position(|b| b == b':')` scans past the closing `}` into
                // unrelated text, so a body like `{foo} see http://x` produced the key
                // "foo} see http" and resumed the value parse mid-token — a tool call that
                // LOOKS well-formed but carries a garbage argument name, which is worse than
                // a rejected parse because the caller acts on it. Stop at the first `}` or
                // `,` seen before any colon, and stay quote-aware so a quoted key may still
                // legitimately contain those bytes (`{"a,b": 1}`).
                //
                // A key in `<|"|>` is read raw up to its closer, like a value (llama.cpp's
                // `gemma4-dict-key`), and used untrimmed; the colon must follow it at once.
                let mut delimited_key: Option<String> = None;
                let mut j = i;
                let mut quote: Option<u8> = None;
                let mut colon: Option<usize> = None;
                let mut stop: Option<usize> = None;
                if s[i..].starts_with(STR_DELIM.as_bytes()) {
                    let (key, end) = read_delimited(s, i)?;
                    // The colon follows the closer directly (`gemma4-dict-key`).
                    if s.get(end) != Some(&b':') {
                        return None;
                    }
                    delimited_key = Some(key);
                    colon = Some(end);
                    j = s.len();
                }
                while j < s.len() {
                    let b = s[j];
                    match quote {
                        Some(q) => {
                            if b == b'\\' {
                                j += 2; // skip the escaped byte, whatever it is
                                continue;
                            }
                            if b == q {
                                quote = None;
                            }
                        }
                        None => match b {
                            b'"' | b'\'' => quote = Some(b),
                            b':' => {
                                colon = Some(j);
                                break;
                            }
                            b'}' | b',' => {
                                stop = Some(j);
                                break;
                            }
                            _ => {}
                        },
                    }
                    j += 1;
                }
                let colon = match colon {
                    Some(c) => c,
                    // `}` closes the object; `,` ends a valueless (malformed) entry — drop it
                    // and carry on with the next one rather than scanning onward for a colon.
                    None => {
                        let at = stop.unwrap_or(s.len());
                        if at < s.len() && s[at] == b'}' {
                            return Some((Value::Object(obj), at + 1));
                        }
                        if at >= s.len() {
                            // No colon and no punctuation left: nothing parseable remains.
                            return Some((Value::Object(obj), i));
                        }
                        i = at + 1;
                        continue;
                    }
                };
                let raw_key = delimited_key.unwrap_or_else(|| {
                    String::from_utf8_lossy(&s[i..colon])
                        .trim()
                        .trim_matches('"')
                        .trim_matches('\'')
                        .to_owned()
                });
                i = colon + 1;
                // A valueless entry (`{a:,b:1}`, `{a:}`) loses THE ENTRY, not the call: binding a
                // value the model never wrote would hand the tool an argument it never asked for,
                // and dropping the whole call over one bad pair throws away the pairs that ARE
                // well-formed. Resume on the delimiter itself so the loop above consumes it —
                // advancing past it here would skip whatever follows.
                let vi = skip_ws(s, i);
                if vi < s.len() && matches!(s[vi], b',' | b'}') {
                    i = vi;
                    continue;
                }
                let (val, ni) = parse_value(s, i, depth + 1)?;
                i = ni;
                obj.insert(raw_key, val);
            }
        }
        b'[' => {
            i += 1;
            let mut arr = Vec::new();
            loop {
                while i < s.len() && matches!(s[i], b' ' | b'\n' | b'\t' | b'\r' | b',') {
                    i += 1;
                }
                if i >= s.len() || s[i] == b']' {
                    if i < s.len() {
                        i += 1;
                    }
                    return Some((Value::Array(arr), i));
                }
                let (val, ni) = parse_value(s, i, depth + 1)?;
                i = ni;
                arr.push(val);
            }
        }
        q @ b'"' | q @ b'\'' => {
            i += 1;
            let mut buf: Vec<u8> = Vec::new();
            while i < s.len() {
                let b = s[i];
                if b == b'\\' && i + 1 < s.len() {
                    let esc = s[i + 1];
                    i += 2;
                    match esc {
                        b'n' => buf.push(b'\n'),
                        b't' => buf.push(b'\t'),
                        b'r' => buf.push(b'\r'),
                        b'"' => buf.push(b'"'),
                        b'\'' => buf.push(b'\''),
                        b'\\' => buf.push(b'\\'),
                        b'/' => buf.push(b'/'),
                        b'b' => buf.push(0x08),
                        b'f' => buf.push(0x0C),
                        b'u' => {
                            if let Some(cp) = read_hex4(s, i) {
                                i += 4;
                                // High surrogate → consume the following `\uXXXX` low surrogate.
                                let ch = if (0xD800..=0xDBFF).contains(&cp)
                                    && s.get(i) == Some(&b'\\')
                                    && s.get(i + 1) == Some(&b'u')
                                {
                                    match read_hex4(s, i + 2) {
                                        Some(lo) if (0xDC00..=0xDFFF).contains(&lo) => {
                                            i += 6;
                                            let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                            char::from_u32(c).unwrap_or('\u{FFFD}')
                                        }
                                        _ => char::from_u32(cp).unwrap_or('\u{FFFD}'),
                                    }
                                } else {
                                    char::from_u32(cp).unwrap_or('\u{FFFD}')
                                };
                                let mut tmp = [0u8; 4];
                                buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                            } else {
                                buf.push(b'u'); // malformed `\u` — keep the letter
                            }
                        }
                        // Unknown escape: drop the backslash, keep the escaped byte.
                        other => buf.push(other),
                    }
                } else if b == q {
                    i += 1;
                    break;
                } else {
                    buf.push(b);
                    i += 1;
                }
            }
            let text = String::from_utf8_lossy(&buf).into_owned();
            Some((Value::String(text), i))
        }
        _ => {
            // bareword / number / bool / null — read until delimiter
            let j_rel = s[i..]
                .iter()
                .position(|&b| matches!(b, b',' | b'}' | b']'))
                .unwrap_or(s.len() - i);
            let j = i + j_rel;
            let tok = String::from_utf8_lossy(&s[i..j]);
            let tok = tok.trim();
            i = j;
            // Leaf values are always parseable (lenient by design) — only the container arms
            // above can return `None`, and only on depth overflow.
            Some(match tok {
                "true" => (Value::Bool(true), i),
                "false" => (Value::Bool(false), i),
                "null" => (Value::Null, i),
                _ => {
                    if let Ok(n) = tok.parse::<i64>() {
                        (Value::Number(n.into()), i)
                    } else if let Ok(f) = tok.parse::<f64>() {
                        // `from_f64` returns None only for non-finite (`inf`/`NaN`), which JSON
                        // can't represent — keep those as the literal string, don't coerce to 0.
                        match serde_json::Number::from_f64(f) {
                            Some(num) => (Value::Number(num), i),
                            None => (Value::String(tok.to_owned()), i),
                        }
                    } else {
                        (Value::String(tok.to_owned()), i)
                    }
                }
            })
        }
    }
}

/// Normalise a parsed tool-call arguments value into a JSON object, wrapping any non-object value
/// (array, number, bare string) in `{"value": ...}` so every [`ToolCall::arguments`] is an object.
fn ensure_object(val: Value) -> Value {
    match val {
        Value::Object(_) => val,
        other => {
            let mut m = serde_json::Map::new();
            m.insert("value".to_owned(), other);
            Value::Object(m)
        }
    }
}

/// Find all `<|tool_call>…<tool_call|>` blocks, parse them, and return:
/// - `clean`: the input text with every block that parsed removed. A block that does not parse (or
///   has no closing marker) stays in `clean` verbatim, as in [`parse_hermes_tool_calls`].
///   Whitespace is kept, except that where a removed block had whitespace on both sides only one
///   gap survives (see [`parse_hermes_tool_calls`]).
/// - the parsed [`ToolCall`] list.
///
/// A `<|"|>`-delimited string argument is taken raw (see `parse_value`), and a block whose
/// string is never closed makes no call (it stays in `clean`).
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_tool_calls_traced(text, &());
    (clean.text, calls)
}

/// [`parse_tool_calls`], carrying `origin` (the trace of `text`) along to the clean text.
fn parse_tool_calls_traced<O: Trace>(text: &str, origin: &O) -> (Traced<O>, Vec<ToolCall>) {
    let mut calls = Vec::new();

    // Work on the original text for finding blocks; collect spans to remove.
    let mut search_from = 0usize;
    let mut spans: Vec<(usize, usize)> = Vec::new();

    while let Some(open_pos) = text[search_from..].find(TC_OPEN) {
        let open_abs = search_from + open_pos;
        let body_start = open_abs + TC_OPEN.len();
        let Some(close_start) = pipe_block_end(text, body_start) else {
            // Unterminated opener (the turn hit its budget mid-call): no call, so it stays.
            break;
        };
        let body = &text[body_start..close_start];
        let close_abs = close_start + TC_CLOSE.len();
        search_from = close_abs;

        // parse body: strip leading "call:"
        let body = body.trim();
        let body = body.strip_prefix("call:").unwrap_or(body);

        let Some(brace) = body.find('{') else {
            continue;
        };
        let name = body[..brace].trim().to_owned();
        if name.is_empty() {
            continue;
        }
        let argstr = &body[brace..];
        // `None` ⇒ the arguments nested past `MAX_VALUE_DEPTH`. Drop the call entirely rather
        // than reporting the truncated prefix as a successful `ToolCall`: the caller executes
        // what it is handed, and a call whose arguments we refused to finish parsing is not
        // one we can vouch for. The block stays in `clean` like any other that did not parse.
        let Some((val, _)) = parse_value(argstr.as_bytes(), 0, 0) else {
            continue;
        };
        let arguments = ensure_object(val);
        calls.push(ToolCall {
            name,
            arguments,
            id: None,
        });
        spans.push((open_abs, close_abs));
    }

    (remove_spans_traced(text, origin, spans), calls)
}

// ---------------------------------------------------------------------------
// Hermes / Qwen tool-call parsing (`<tool_call>{json}</tool_call>`)
// ---------------------------------------------------------------------------

pub(crate) const HERMES_OPEN: &str = "<tool_call>";
pub(crate) const HERMES_CLOSE: &str = "</tool_call>";

/// Parse the Hermes / Qwen tool-call format — `<tool_call>{"name":..,"arguments":{..}}</tool_call>`
/// (the format Qwen3 and most OSS function-calling models emit, and what the GGUF chat templates
/// render). Returns `(clean, calls)`: `clean` is the text with every block that parsed removed;
/// `calls` the parsed invocations. The body is real JSON, so it's parsed with serde (no hand-rolled
/// scanner); `arguments` (or `parameters` when `arguments` is absent) is accepted as either an
/// object or an embedded JSON string and normalised to a JSON object (non-object values wrap in
/// `{"value": ...}`, matching [`parse_tool_calls`]).
///
/// A block that does not become a call stays in `clean` verbatim — one whose body parses as
/// neither dialect, and an unterminated `<tool_call>` (the turn hit the token budget mid-call).
/// Every block is either a call or shown, so a call the model got wrong is visible rather than
/// silently lost; the same rule [`parse_tool_calls`] applies to the pipe-marker dialect. Nothing is
/// trimmed, and the text either side of a removed block keeps its own whitespace — except that
/// whitespace on both sides of it leaves one gap, not two: the side holding a line break, so a
/// call on its own line does not join the paragraphs around it, and otherwise one space, so
/// `A <call> B` reads `A B`.
///
/// `tools` types the XML dialect's parameters: one the tool's schema declares a string stays the
/// literal text, as in llama.cpp's qwen3-coder parser.
pub fn parse_hermes_tool_calls(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_hermes_tool_calls_traced(text, &(), tools);
    (clean.text, calls)
}

/// [`parse_hermes_tool_calls`], carrying `origin` (the trace of `text`) along to the clean text.
fn parse_hermes_tool_calls_traced<O: Trace>(
    text: &str,
    origin: &O,
    tools: &ToolSchemas,
) -> (Traced<O>, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut from = 0usize;
    while let Some(open) = text[from..].find(HERMES_OPEN) {
        let open_abs = from + open;
        let body_start = open_abs + HERMES_OPEN.len();
        let Some(close_rel) = text[body_start..].find(HERMES_CLOSE) else {
            // Unterminated opener: no call, so it stays.
            break;
        };
        let body = text[body_start..body_start + close_rel].trim();
        let close_abs = body_start + close_rel + HERMES_CLOSE.len();
        from = close_abs;
        if let Some(call) = parse_hermes_body(body, tools) {
            calls.push(call);
            spans.push((open_abs, close_abs));
        }
    }
    (remove_spans_traced(text, origin, spans), calls)
}

/// Parse one `<tool_call>` body into a [`ToolCall`]. Two body dialects exist in the wild:
/// - Hermes/Qwen3 JSON: `{"name":..,"arguments":..}` (accepting `"parameters"` when `"arguments"`
///   is absent; tolerated as a nested object or an embedded JSON string, normalised to an object);
/// - the XML-parameter format Qwen3.5/3.6-class templates mandate (llama.cpp's "qwen3-coder"
///   handler): `<function=NAME><parameter=KEY>VALUE</parameter>…</function>` — the model follows
///   its template, so a JSON-only parser silently DROPPED these calls (empty serve replies with
///   `finish_reason:"stop"`, found via hrdr against Qwen3.6-27B).
fn parse_hermes_body(body: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    if let Ok(v) = serde_json::from_str::<Value>(body) {
        let name = v
            .get("name")?
            .as_str()
            .filter(|s| !s.is_empty())?
            .to_owned();
        let raw_args = match v.get("arguments").or_else(|| v.get("parameters")) {
            Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::String(s.clone())),
            Some(other) => other.clone(),
            None => Value::Object(serde_json::Map::new()),
        };
        let arguments = ensure_object(raw_args);
        return Some(ToolCall {
            name,
            arguments,
            id: None,
        });
    }
    parse_xml_function_body(body, tools)
}

const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// The XML-parameter dialect: `<function=NAME>`, zero or more
/// `<parameter=KEY>\nVALUE\n</parameter>` blocks (values may span lines), then an optional
/// `</function>`. Whitespace may surround each piece.
/// Each value is typed by the parameter's declared kinds in `tools` ([`coerce_xml_value`]), as
/// llama.cpp's qwen3-coder parser types it: a parameter declared a string stays the literal text.
///
/// A block that does not parse completely is `None` (not a call), so it is shown: a parameter
/// with no closing `</parameter>`, a compact value (one not starting with a newline) that
/// contains another `<parameter=` opener, or any text other than whitespace around the
/// parameters (a `</function>` aside, and only at the end). A newline-framed value is read as
/// [`framed_value_end`] says and may contain these tags.
fn parse_xml_function_body(body: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    let body = body.trim();
    let rest = body.strip_prefix("<function=")?;
    let name_end = rest.find('>')?;
    let name = rest[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut rest = rest[name_end + 1..].trim_start();
    while let Some(after) = rest.strip_prefix(PARAM_OPEN) {
        let key_end = after.find('>')?;
        let key = after[..key_end].trim().to_owned();
        let val_area = &after[key_end + 1..];
        let (raw, after_value) = match framed_value_end(val_area) {
            Some(end) => (&val_area[..end.value_end], &val_area[end.rest_start..]),
            None => {
                let vend = val_area.find(PARAM_CLOSE)?;
                let raw = &val_area[..vend];
                if raw.contains(PARAM_OPEN) {
                    return None;
                }
                (raw, &val_area[vend + PARAM_CLOSE.len()..])
            }
        };
        let value = coerce_xml_value(raw, tools.param_types(&name, &key));
        args.insert(key, value);
        rest = after_value.trim_start();
    }
    let tail = rest.strip_prefix("</function>").unwrap_or(rest);
    if !tail.trim().is_empty() {
        return None;
    }
    Some(ToolCall {
        name,
        arguments: Value::Object(args),
        id: None,
    })
}

/// Where a newline-framed parameter value ends: `value_end` is just past the newline before the
/// closing tag (the framing newline stays in the value, as [`coerce_xml_value`] expects) and
/// `rest_start` just past `</parameter>`.
struct FramedEnd {
    value_end: usize,
    rest_start: usize,
}

/// The end of a value area that starts with `\n`, close to llama.cpp's qwen3-coder parser: at the
/// first `\n</parameter>` followed, after any whitespace, by the next `<parameter=`, a
/// `</function>` or the end of the text. Such a value may mention `<parameter=` or a
/// `</parameter>` that no newline precedes. `None` when the area is not framed or never closes
/// that way, leaving the compact rules to the caller.
fn framed_value_end(val_area: &str) -> Option<FramedEnd> {
    const FRAMED_CLOSE: &str = "\n</parameter>";
    if !val_area.starts_with('\n') {
        return None;
    }
    let mut from = 0;
    while let Some(i) = val_area[from..].find(FRAMED_CLOSE) {
        let close = from + i;
        let rest_start = close + FRAMED_CLOSE.len();
        let after = &val_area[rest_start..];
        let after_ws = after.trim_start();
        if after_ws.is_empty()
            || after_ws.starts_with(PARAM_OPEN)
            || after_ws.starts_with("</function>")
        {
            return Some(FramedEnd {
                value_end: close + 1,
                rest_start,
            });
        }
        from = close + 1;
    }
    None
}

/// One XML parameter's value, typed by the kinds its schema declares (`types`; `None` when the
/// tool or parameter is not declared). `raw` is the text between the parameter tags, framing
/// newlines included.
///
/// - undeclared, or an empty set (a `$ref` cycle): JSON when it parses, else the trimmed text;
/// - string only: the literal text, never parsed, with one framing newline stripped at each end
///   so a file's indentation and trailing blank lines survive;
/// - no string: JSON when it parses, else the trimmed text (llama.cpp would fail the call here);
/// - string and others: JSON only when it parses to a declared kind, else the literal text.
fn coerce_xml_value(raw: &str, types: Option<ParamTypes>) -> Value {
    let trimmed = raw.trim();
    let parsed = || serde_json::from_str::<Value>(trimmed);
    let literal = || {
        let text = raw.strip_prefix('\n').unwrap_or(raw);
        Value::String(text.strip_suffix('\n').unwrap_or(text).to_owned())
    };
    match types {
        Some(t) if t.is_only_string() => literal(),
        Some(t) if t.has(ParamTypes::STRING) => match parsed() {
            Ok(v) if !v.is_string() && t.admits(&v) => v,
            _ => literal(),
        },
        _ => parsed().unwrap_or_else(|_| Value::String(trimmed.to_owned())),
    }
}

/// Dialect-aware tool-call extraction — THE entry point consumers should use. Supported models
/// emit three tool-call dialects, per their GGUF chat templates:
/// - Hermes/Qwen3 JSON and the Qwen3.5/3.6 XML-parameter body, both inside `<tool_call>` tags
///   ([`parse_hermes_tool_calls`]);
/// - the gemma-4 / E2B / DiffusionGemma pipe-marker form `<|tool_call>call:NAME{..}<tool_call|>`
///   ([`parse_tool_calls`]) — serve previously never tried this one, silently dropping those
///   models' calls;
/// - Llama-3.x's bare-JSON form: the template instructs `{"name": .., "parameters": {..}}` as
///   the WHOLE response, no markers at all.
///
/// The two marked dialects are both parsed, the pipe form from what the Hermes pass left, so a
/// reply mixing them fires every call (Hermes calls first) instead of showing the second dialect's
/// markup. The bare-JSON form is tried only when neither found a call, and only counts when the
/// entire (trimmed) body is a single such object, so ordinary prose mentioning JSON is never
/// misparsed, and the object must name one of the declared `tools`: a JSON answer such as
/// `{"name": "Alice"}` is an answer. Callers gate on tools-present as before.
pub fn parse_any_tool_calls(text: &str, tools: &ToolSchemas) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_any_tool_calls_traced::<()>(text, tools);
    (clean.text, calls)
}

/// [`parse_any_tool_calls`], with the clean text's [`Trace`] back to `text`.
pub(crate) fn parse_any_tool_calls_traced<O: Trace>(
    text: &str,
    tools: &ToolSchemas,
) -> (Traced<O>, Vec<ToolCall>) {
    let identity = O::identity(text.len());
    let (clean, mut calls) = parse_hermes_tool_calls_traced(text, &identity, tools);
    let (clean, pipe) = parse_tool_calls_traced(&clean.text, &clean.origin);
    calls.extend(pipe);
    if !calls.is_empty() {
        return (clean, calls);
    }
    // The bare-JSON arm returns an EMPTY `clean` while the two arms above preserve the
    // surrounding prose through their own `clean`. That asymmetry is deliberate, not an
    // oversight: the other two dialects delimit the call with markers, so text outside the
    // markers is genuine assistant prose that must survive. Llama-3.x has no markers — its
    // template instructs the model to make the WHOLE response the JSON object, and
    // `parse_bare_json_call` only matches when the entire trimmed body is that object. So
    // by construction there is no surrounding text to preserve here: everything `text`
    // holds IS the call, and echoing it back as content would print the raw JSON to the
    // user on top of dispatching the call.
    if let Some(call) = parse_bare_json_call(text, tools) {
        return (Traced::default(), vec![call]);
    }
    let lo = text.len() - text.trim_start().len();
    let hi = lo + text.trim().len();
    let mut trimmed = Traced::default();
    trimmed.push_from(text, &identity, lo..hi);
    (trimmed, Vec::new())
}

/// Llama-3.x dialect: the whole body is one JSON object `{"name": .., "parameters"|"arguments":
/// {..}}` (the template literally instructs 'respond with JSON for a function call' in exactly
/// this format). Anything else — prose, JSON missing "name", arrays, or a `name` that is not one
/// of the declared `tools` — is not a call.
pub(crate) fn parse_bare_json_call(text: &str, tools: &ToolSchemas) -> Option<ToolCall> {
    let t = text.trim();
    if !t.starts_with('{') || !t.ends_with('}') {
        return None;
    }
    let v: Value = serde_json::from_str(t).ok()?;
    let name = v.get("name")?.as_str()?.to_owned();
    if !tools.declares(&name) {
        return None;
    }
    let arguments = match v.get("parameters").or_else(|| v.get("arguments")) {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(Value::String(s)) => {
            ensure_object(serde_json::from_str(s).unwrap_or(Value::String(s.clone())))
        }
        None => Value::Object(serde_json::Map::new()),
        Some(_) => return None,
    };
    Some(ToolCall {
        name,
        arguments,
        id: None,
    })
}

// ---------------------------------------------------------------------------
// Reasoning split (`<think>…</think>`)
// ---------------------------------------------------------------------------

use crate::stream::think_gate::{leading_think, LeadingThink};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Format-aware reasoning split: channel-marker output (E2B/gpt-oss `<|channel>thought…<channel|>`)
/// goes through [`split_channels`], everything else through [`split_think`]. Batch helper; live
/// streaming (`infr run` display, `infr serve` deltas) and REPL history use [`crate::ChatStream`].
pub fn split_reasoning(text: &str, thinking: bool) -> (String, String) {
    if MARKERS.iter().any(|m| text.contains(m)) {
        split_channels(text)
    } else {
        split_think(text, thinking)
    }
}

/// Split output into `(reasoning, content)` on the `<think>…</think>` markers Qwen3/DeepSeek-R1
/// emit — stripping EVERY reasoning span, not just the first (a constrained/looped turn can emit
/// several). Handles the prefilled-`<think>` case where the open marker was added by the template
/// (output then starts mid-reasoning and only the close marker appears) and an unterminated open
/// (truncated turn — the tail is reasoning). No marker ⇒ all content, empty reasoning. Batch
/// `<think>` helper; live streaming (`infr run` display, `infr serve` deltas) and REPL history use
/// [`crate::ChatStream`].
///
/// `thinking` is whether thinking was on for the request, as for [`crate::ChatStream::new`]: off,
/// only a `<think>` the text opens with (after whitespace) is reasoning, the one block up to its
/// `</think>` (or the end); everything else, a later `<think>` or a stray `</think>` included, is
/// content, as the stream shows it.
pub fn split_think(text: &str, thinking: bool) -> (String, String) {
    if !thinking {
        let LeadingThink::At(open) = leading_think(text) else {
            return (String::new(), text.trim().to_owned());
        };
        let rest = &text[open + THINK_OPEN.len()..];
        let (reasoning, after) = match rest.find(THINK_CLOSE) {
            Some(c) => (&rest[..c], &rest[c + THINK_CLOSE.len()..]),
            None => (rest, ""),
        };
        let content = format!("{}{after}", &text[..open]);
        return (reasoning.trim().to_owned(), content.trim().to_owned());
    }
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut rest = text;
    while !rest.is_empty() {
        let open = rest.find(THINK_OPEN);
        let close = rest.find(THINK_CLOSE);
        match (open, close) {
            // Close before (or without) an open: prefilled-`<think>` — the head is reasoning.
            // `trim_start_matches` tolerates a stray duplicate open marker.
            (o, Some(c)) if o.is_none_or(|o| c < o) => {
                reasoning.push_str(rest[..c].trim_start_matches(THINK_OPEN));
                rest = &rest[c + THINK_CLOSE.len()..];
            }
            // Open..close pair (the guard above rules out c < o).
            (Some(o), Some(c)) => {
                content.push_str(&rest[..o]);
                reasoning.push_str(&rest[o + THINK_OPEN.len()..c]);
                rest = &rest[c + THINK_CLOSE.len()..];
            }
            // Open with no close (truncated / max tokens) — the tail is reasoning.
            (Some(o), None) => {
                content.push_str(&rest[..o]);
                reasoning.push_str(&rest[o + THINK_OPEN.len()..]);
                rest = "";
            }
            (None, None) => {
                content.push_str(rest);
                rest = "";
            }
            // Unreachable: `(None, Some(_))` is consumed by the first arm's guard.
            (None, Some(_)) => unreachable!("guarded above"),
        }
    }
    (reasoning.trim().to_owned(), content.trim().to_owned())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// No tool declared: the marked dialects parse, a bare-JSON object never is a call.
    fn no_tools() -> ToolSchemas {
        ToolSchemas::default()
    }

    /// The tools the dialect tests call: `ls`, `get_weather` and `bash`, no parameter typed.
    fn declared() -> ToolSchemas {
        ToolSchemas::from_tools(&json!([
            {"type": "function", "function": {"name": "ls"}},
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "bash"}},
        ]))
    }

    /// `write_file(path: string, content: string, n: integer, any: no type, mixed: string|number)`.
    fn write_file_tools() -> ToolSchemas {
        ToolSchemas::from_tools(&json!([{"type": "function", "function": {
            "name": "write_file",
            "parameters": {"type": "object", "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "n": {"type": "integer"},
                "any": {},
                "mixed": {"type": ["string", "number"]},
                "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            }},
        }}]))
    }

    fn xml_call(params: &str) -> String {
        format!("<tool_call>\n<function=write_file>\n{params}</function>\n</tool_call>")
    }

    // --- split_channels --------------------------------------------------

    #[test]
    fn split_channels_reasoning_and_answer() {
        let full = "<|channel>thought\nI need to think about this.\n<channel|>The answer is 42.";
        let (r, c) = split_channels(full);
        assert_eq!(r, "I need to think about this.", "reasoning mismatch");
        assert_eq!(c, "The answer is 42.", "content mismatch");
    }

    #[test]
    fn split_channels_no_marker_returns_reasoning_only() {
        let full = "<|channel>thought\nOnly reasoning here, no final marker.";
        let (r, c) = split_channels(full);
        assert_eq!(r, "Only reasoning here, no final marker.");
        assert_eq!(c, "", "content should be empty when marker absent");
    }

    #[test]
    fn split_channels_strips_all_marker_variants() {
        // Both head and tail may contain stray markers from the model.
        let full = "<|channel|>thought\nsome thought<|channel|><channel|>the answer";
        let (r, c) = split_channels(full);
        assert!(!r.contains("<|channel"), "stray markers in reasoning");
        assert!(!c.contains("<channel|"), "stray markers in content");
        assert_eq!(r, "some thought");
        assert_eq!(c, "the answer");
    }

    #[test]
    fn split_channels_empty_input() {
        let (r, c) = split_channels("");
        assert_eq!(r, "");
        assert_eq!(c, "");
    }

    // --- parse_tool_calls ------------------------------------------------

    #[test]
    fn parse_tool_calls_bash_single_arg() {
        // Strings wrapped in <|"|>…<|"|>
        let text = r#"<|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>"#;
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments, json!({"command": "ls"}));
        assert_eq!(
            clean.trim(),
            "",
            "clean should have no leftover tool-call text"
        );
    }

    #[test]
    fn parse_tool_calls_multi_arg() {
        let text = r#"<|tool_call>call:write_file{path:<|"|>/tmp/x.txt<|"|>,content:<|"|>hello<|"|>}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(
            calls[0].arguments,
            json!({"path": "/tmp/x.txt", "content": "hello"})
        );
    }

    #[test]
    fn parse_tool_calls_nested_values() {
        // Nested object + array
        let text = r#"<|tool_call>call:query{filter:{field:<|"|>name<|"|>,values:[<|"|>a<|"|>,<|"|>b<|"|>]}}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "query");
        let args = &calls[0].arguments;
        assert_eq!(args["filter"]["field"], json!("name"));
        assert_eq!(args["filter"]["values"], json!(["a", "b"]));
    }

    #[test]
    fn parse_tool_calls_numeric_and_bool_args() {
        let text = r#"<|tool_call>call:set_config{timeout:30,enabled:true,ratio:0.5}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["timeout"], json!(30));
        assert_eq!(calls[0].arguments["enabled"], json!(true));
        // f64 comparison via as_f64
        let ratio = calls[0].arguments["ratio"].as_f64().unwrap();
        assert!((ratio - 0.5).abs() < 1e-9);
    }

    #[test]
    fn parse_tool_calls_no_tool_call_empty_vec() {
        let text = "Just a plain answer with no tool calls.";
        let (clean, calls) = parse_tool_calls(text);
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    #[test]
    fn unexpected_container_delimiter_is_not_a_value() {
        assert!(
            parse_value(b"}", 0, 0).is_none(),
            "a value parser must reject a delimiter without consuming it"
        );
    }

    #[test]
    fn malformed_array_delimiter_does_not_loop() {
        let (_, calls) = parse_tool_calls("<|tool_call>call:x{a:[}]}<tool_call|>");
        assert!(calls.is_empty());
    }

    /// Where the delimiter rejection draws its line, asserted rather than described. A valueless
    /// entry costs THAT ENTRY and nothing else — the surrounding call survives with the pairs that
    /// did parse, which is the whole point: a model that fumbles one argument should not lose the
    /// other four. Only a malformation with no entry to drop (a stray delimiter inside an ARRAY)
    /// takes the call down, because there the loop cannot otherwise advance.
    #[test]
    fn a_valueless_entry_costs_only_itself() {
        let args = |t: &str| {
            let (_, calls) = parse_tool_calls(t);
            calls.first().map(|c| c.arguments.clone())
        };

        // The entry goes; its siblings, on both sides of it, stay.
        assert_eq!(
            args(r#"<|tool_call>call:x{a:,b:<|"|>We have something<|"|>}<tool_call|>"#),
            Some(serde_json::json!({ "b": "We have something" }))
        );
        assert_eq!(
            args("<|tool_call>call:x{a:1,b:,c:3}<tool_call|>"),
            Some(serde_json::json!({ "a": 1, "c": 3 }))
        );
        // Sole entry valueless → the call still fires, with no arguments.
        assert_eq!(
            args("<|tool_call>call:x{a:}<tool_call|>"),
            Some(serde_json::json!({}))
        );

        // Truncated rather than valueless: the value position runs off the end.
        assert_eq!(
            args("<|tool_call>call:x{a:<tool_call|>"),
            Some(serde_json::json!({ "a": null })),
            "a stream cut mid-value must still yield a best-effort call"
        );

        // Well-formed input is untouched, including empty containers.
        assert_eq!(
            args("<|tool_call>call:x{a:1,b:[1,2],c:{}}<tool_call|>"),
            Some(serde_json::json!({ "a": 1, "b": [1, 2], "c": {} }))
        );

        // No entry to drop and no way forward: the array arm still takes the whole call down,
        // which is what stops the unbounded-allocation loop.
        assert!(parse_tool_calls("<|tool_call>call:x{a:[}]}<tool_call|>")
            .1
            .is_empty());
    }

    /// Every container loop must advance its cursor on every path.
    ///
    /// This parser runs on model output, which in `infr serve` is steerable by whoever sent the
    /// request, so a body that leaves the cursor parked is not a parse quirk — it is a hang and an
    /// unbounded allocation reachable from a single HTTP request. That shipped once already
    /// (`{a:[}]}`, where the bareword arm returned at `}` without consuming it), and the object
    /// arm's valueless-entry skip is a second place that has to get this right.
    ///
    /// Cheap enough to be exhaustive rather than sampled, which is what makes it a regression test
    /// and not a fuzz run: every 6-byte body over the punctuation that drives those loops. There is
    /// nothing to assert about the RESULTS — the property is only that each call returns at all, so
    /// a regression shows up as this test hanging or exhausting memory rather than failing.
    #[test]
    fn delimiter_soup_always_terminates() {
        let alphabet = ["{", "}", "[", "]", ",", ":", "a", "\"", STR_DELIM];
        let mut n = 0u64;
        for w in 0..alphabet.len().pow(6) {
            let mut body = String::new();
            let mut x = w;
            for _ in 0..6 {
                body.push_str(alphabet[x % alphabet.len()]);
                x /= alphabet.len();
            }
            let text = format!("<|tool_call>call:x{body}<tool_call|>");
            let _ = parse_tool_calls(&text);
            n += 1;
        }
        assert_eq!(n, 531_441, "every case must have returned");
    }

    #[test]
    fn parse_tool_calls_multiple_calls() {
        let text = "<|tool_call>call:foo{x:<|\"|>1<|\"|>}<tool_call|> middle <|tool_call>call:bar{y:<|\"|>2<|\"|>}<tool_call|> suffix.";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "foo");
        assert_eq!(calls[1].name, "bar");
        assert!(clean.contains("middle"));
        assert!(clean.contains("suffix"));
    }

    #[test]
    fn parse_tool_calls_text_preserved_around_blocks() {
        let text = "Before.<|tool_call>call:ping{}<tool_call|>After.";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert!(
            clean.contains("Before.") || clean.contains("After."),
            "surrounding text should survive: {clean:?}"
        );
    }

    // --- parse_hermes_tool_calls (Qwen3 / Hermes) ------------------------

    #[test]
    fn hermes_single_call_object_args() {
        let text =
            "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].arguments, json!({"command": "ls"}));
        assert_eq!(clean, "");
    }

    #[test]
    fn hermes_string_args_are_reparsed() {
        // Some templates emit arguments as an embedded JSON string.
        let text = r#"<tool_call>{"name":"get","arguments":"{\"id\":7}"}</tool_call>"#;
        let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"id": 7}));
    }

    #[test]
    fn hermes_accepts_parameters_key() {
        // Object form under `parameters`.
        let text = r#"<tool_call>{"name":"get_weather","parameters":{"city":"Paris"}}</tool_call>"#;
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, json!({"city": "Paris"}));

        // Stringified JSON form under `parameters`.
        let text =
            r#"<tool_call>{"name":"get_weather","parameters":"{\"city\":\"Paris\"}"}</tool_call>"#;
        let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"city": "Paris"}));

        // When both keys are present, `arguments` wins.
        let text = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Lyon"},"parameters":{"city":"Paris"}}</tool_call>"#;
        let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"city": "Lyon"}));
    }

    #[test]
    fn hermes_wraps_non_object_arguments_in_value_object() {
        for (raw, want) in [
            (
                r#"<tool_call>{"name":"f","arguments":[1,2]}</tool_call>"#,
                json!({"value": [1, 2]}),
            ),
            (
                r#"<tool_call>{"name":"f","arguments":42}</tool_call>"#,
                json!({"value": 42}),
            ),
            (
                r#"<tool_call>{"name":"f","arguments":"raw text"}</tool_call>"#,
                json!({"value": "raw text"}),
            ),
            (
                r#"<tool_call>{"name":"f","parameters":[true]}</tool_call>"#,
                json!({"value": [true]}),
            ),
        ] {
            let (_, calls) = parse_hermes_tool_calls(raw, &no_tools());
            assert_eq!(calls.len(), 1, "{raw}");
            assert_eq!(calls[0].arguments, want, "{raw}");
        }
    }

    #[test]
    fn hermes_multiple_calls_and_surrounding_text() {
        let text = "ok <tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call> then <tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert!(clean.contains("ok") && clean.contains("then"));
    }

    #[test]
    fn hermes_no_calls_passes_text_through() {
        let text = "Just an answer.";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, "Just an answer.");
    }

    #[test]
    fn hermes_malformed_body_is_skipped() {
        let text = "<tool_call>not json</tool_call>";
        let (_, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
    }

    #[test]
    fn hermes_empty_name_is_rejected() {
        let text = r#"<tool_call>{"name":"","arguments":{}}</tool_call>"#;
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    /// An unterminated `<tool_call>` (the turn ran out of budget mid-call) makes no call, so it
    /// stays in `clean`: what the model wrote is shown rather than silently lost — the same rule
    /// `parse_tool_calls_dangling_opener_is_kept` pins for the pipe-marker dialect.
    #[test]
    fn hermes_dangling_opener_is_kept() {
        let text = "Answer text.<tool_call>{\"name\":\"foo\",\"argum";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    /// A block whose body parses as NEITHER dialect makes no call — that half is
    /// `hermes_malformed_body_is_skipped` — and stays in `clean` verbatim, alone or beside a
    /// block that did parse, which is removed with nothing else but the second of the two gaps it
    /// sat between.
    #[test]
    fn hermes_unparseable_block_is_kept() {
        let text = "Sure.<tool_call>not json</tool_call>Done.";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);

        let good = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
        let (clean, calls) =
            parse_hermes_tool_calls(&format!("A {good} B{}", &text[5..]), &no_tools());
        assert_eq!(calls.len(), 1);
        assert_eq!(clean, "A B<tool_call>not json</tool_call>Done.");
    }

    // --- split_think -----------------------------------------------------

    #[test]
    fn think_splits_reasoning_and_content() {
        let (r, c) = split_think("<think>\nplanning\n</think>\nThe answer is 42.", true);
        assert_eq!(r, "planning");
        assert_eq!(c, "The answer is 42.");
    }

    #[test]
    fn think_prefilled_open_marker() {
        // Template prefilled `<think>`, so output begins mid-reasoning with only the close marker.
        let (r, c) = split_think("reasoning here</think>answer", true);
        assert_eq!(r, "reasoning here");
        assert_eq!(c, "answer");
    }

    #[test]
    fn think_off_reads_only_a_leading_block() {
        // The quoted tags are prose when thinking is off: they stay content.
        let (r, c) = split_think("Wrap it in <think>plan</think> tags.", false);
        assert_eq!(
            (r.as_str(), c.as_str()),
            ("", "Wrap it in <think>plan</think> tags.")
        );
        let (r, c) = split_think("reasoning</think>answer", false);
        assert_eq!((r.as_str(), c.as_str()), ("", "reasoning</think>answer"));
        // A leading block still is reasoning; a second one after it is content.
        let (r, c) = split_think("<think>a</think>x<think>b</think>y", false);
        assert_eq!((r.as_str(), c.as_str()), ("a", "x<think>b</think>y"));
        let (r, c) = split_think("<think>a", false);
        assert_eq!((r.as_str(), c.as_str()), ("a", ""));
        // Thinking on reads the same quoted text as reasoning.
        let (r, c) = split_think("Wrap it in <think>plan</think> tags.", true);
        assert_eq!((r.as_str(), c.as_str()), ("plan", "Wrap it in  tags."));
    }

    #[test]
    fn think_absent_is_all_content() {
        let (r, c) = split_think("plain answer", true);
        assert_eq!(r, "");
        assert_eq!(c, "plain answer");
    }

    #[test]
    fn parses_xml_function_tool_call_qwen36() {
        let text = "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(clean.is_empty(), "clean: {clean:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ls");
        assert_eq!(calls[0].arguments["path"], serde_json::json!("."));
    }

    #[test]
    fn any_dialect_pipe_marker_gemma4() {
        let text = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
        let (_, calls) = parse_any_tool_calls(text, &declared());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
    }

    #[test]
    fn any_dialect_xml_function_qwen36() {
        let text = "<tool_call>\n<function=ls>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>";
        let (_, calls) = parse_any_tool_calls(text, &declared());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ls");
    }

    #[test]
    fn any_dialect_bare_json_llama3() {
        let text = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
        let (clean, calls) = parse_any_tool_calls(text, &declared());
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], serde_json::json!("Paris"));

        // Stringified non-object arguments wrap in `{"value": ...}`, keeping `arguments` an object.
        let text = r#"{"name": "ls", "arguments": "[1,2]"}"#;
        let (clean, calls) = parse_any_tool_calls(text, &declared());
        assert!(clean.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ls");
        assert_eq!(calls[0].arguments, json!({"value": [1, 2]}));
    }

    #[test]
    fn a_bare_json_object_naming_no_declared_tool_is_not_a_call() {
        let text = r#"{"name": "Alice", "age": 30}"#;
        for tools in [no_tools(), declared()] {
            let (clean, calls) = parse_any_tool_calls(text, &tools);
            assert!(calls.is_empty(), "{calls:?}");
            assert_eq!(clean, text);
        }
    }

    #[test]
    fn xml_string_parameters_stay_literal() {
        let text = xml_call(
            "<parameter=path>\ntrue\n</parameter>\n\
             <parameter=content>\n{\"a\": 1}\n</parameter>\n\
             <parameter=n>\n123\n</parameter>\n",
        );
        let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
        assert_eq!(
            calls[0].arguments,
            json!({"path": "true", "content": "{\"a\": 1}", "n": 123})
        );
        let (_, calls) = parse_hermes_tool_calls(
            &xml_call("<parameter=content>\n123\n</parameter>\n"),
            &write_file_tools(),
        );
        assert_eq!(calls[0].arguments, json!({"content": "123"}));
    }

    #[test]
    fn a_string_parameter_keeps_its_indentation_and_blank_lines() {
        let text = xml_call("<parameter=content>\n    fn main() {}\n\n</parameter>\n");
        let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
        assert_eq!(calls[0].arguments, json!({"content": "    fn main() {}\n"}));
    }

    #[test]
    fn xml_union_types_coerce_only_to_declared_types() {
        let call = |param: &str, raw: &str| {
            let text = xml_call(&format!("<parameter={param}>\n{raw}\n</parameter>\n"));
            parse_hermes_tool_calls(&text, &write_file_tools()).1[0].arguments[param].clone()
        };
        assert_eq!(call("mixed", "12"), json!(12));
        assert_eq!(call("mixed", "true"), json!("true"));
        assert_eq!(call("mixed", "\"q\""), json!("\"q\""));
        assert_eq!(call("maybe", "null"), json!(null));
        assert_eq!(call("maybe", "7"), json!("7"));
        // No string among the kinds: JSON, else the text.
        assert_eq!(call("n", "7"), json!(7));
        assert_eq!(call("n", "seven"), json!("seven"));
    }

    #[test]
    fn xml_undeclared_parameter_keeps_json_coercion() {
        let text = "<tool_call>\n<function=other>\n<parameter=a>\n12\n</parameter>\n\
                    <parameter=b>\nhi\n</parameter>\n</function>\n</tool_call>";
        for tools in [no_tools(), write_file_tools()] {
            let (_, calls) = parse_hermes_tool_calls(text, &tools);
            assert_eq!(calls[0].arguments, json!({"a": 12, "b": "hi"}));
        }
        // A declared tool's undeclared parameter, and a parameter declared with no `type`.
        let text =
            xml_call("<parameter=zzz>\n5\n</parameter>\n<parameter=any>\ntrue\n</parameter>\n");
        let (_, calls) = parse_hermes_tool_calls(&text, &write_file_tools());
        assert_eq!(calls[0].arguments, json!({"zzz": 5, "any": true}));
    }

    #[test]
    fn an_xml_block_with_an_unclosed_parameter_is_shown_not_called() {
        let text = "<tool_call>\n<function=f><parameter=a>1</parameter><parameter=b>2</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    #[test]
    fn an_xml_parameter_with_no_key_terminator_is_shown_not_called() {
        let text = "<tool_call>\n<function=f><parameter=a>1</parameter><parameter=b</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    #[test]
    fn an_xml_value_containing_another_parameter_opener_is_shown_not_called() {
        let text = "<tool_call>\n<function=f><parameter=a>1<parameter=b>2</parameter></function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    #[test]
    fn a_framed_xml_value_may_mention_the_parameter_tag() {
        let text = "<tool_call>\n<function=f>\n<parameter=content>\nUse <parameter=x> tags\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(
            calls[0].arguments,
            json!({"content": "Use <parameter=x> tags"})
        );
    }

    #[test]
    fn a_framed_xml_value_keeps_a_literal_close_tag_that_no_newline_precedes() {
        let text = "<tool_call>\n<function=f>\n<parameter=content>\nend with </parameter> mid-line\nmore\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(
            calls[0].arguments,
            json!({"content": "end with </parameter> mid-line\nmore", "n": 7})
        );
    }

    #[test]
    fn a_framed_value_closed_with_the_next_parameter_directly_after_still_parses() {
        for gap in ["", " ", "\r\n"] {
            let text = format!(
                "<tool_call>\n<function=f>\n<parameter=a>\nfoo\n</parameter>{gap}<parameter=b>\n2\n</parameter>\n</function>\n</tool_call>"
            );
            let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
            assert_eq!(clean, "", "{gap:?}");
            assert_eq!(calls[0].arguments, json!({"a": "foo", "b": 2}), "{gap:?}");
        }
    }

    #[test]
    fn an_empty_framed_xml_value_is_an_empty_string() {
        let text =
            "<tool_call>\n<function=f>\n<parameter=a>\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(calls[0].arguments, json!({"a": ""}));
    }

    #[test]
    fn a_framed_value_close_followed_by_other_text_is_shown_not_called() {
        let text = "<tool_call>\n<function=f>\n<parameter=a>\nfoo\n</parameter>\nstray words\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    #[test]
    fn a_framed_value_close_before_another_parameter_ends_the_value() {
        // Ambiguous: the text may be one value holding a close line, or two parameters. Pinned as
        // two, the reading the format's own framing gives.
        let text = "<tool_call>\n<function=f>\n<parameter=content>\nx\n</parameter>\n<parameter=y>\nz\n</parameter>\n</function>\n</tool_call>";
        let (clean, calls) = parse_hermes_tool_calls(text, &no_tools());
        assert_eq!(clean, "");
        assert_eq!(calls[0].arguments, json!({"content": "x", "y": "z"}));
    }

    #[test]
    fn xml_text_around_the_parameters_makes_the_block_shown_not_called() {
        for body in [
            "<function=f>junk<parameter=a>1</parameter></function>",
            "<function=f><parameter=a>1</parameter>junk<parameter=b>2</parameter></function>",
            "<function=f><parameter=a>1</parameter>junk</function>",
            "<function=f><parameter=a>1</parameter></function>junk",
        ] {
            let text = format!("<tool_call>\n{body}\n</tool_call>");
            let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
            assert!(calls.is_empty(), "{body}");
            assert_eq!(clean, text);
        }
    }

    #[test]
    fn a_compact_xml_call_with_no_newlines_or_closing_function_tag_parses() {
        for tail in ["</function>", ""] {
            let text = format!(
                "<tool_call><function=f><parameter=a>1</parameter><parameter=b>hi</parameter>{tail}</tool_call>"
            );
            let (clean, calls) = parse_hermes_tool_calls(&text, &no_tools());
            assert_eq!(clean, "");
            assert_eq!(calls[0].arguments, json!({"a": 1, "b": "hi"}));
        }
    }

    #[test]
    fn any_dialect_prose_with_json_is_not_a_call() {
        let text = "The config looks like {\"name\": \"x\"} but I did not call anything.";
        let (clean, calls) = parse_any_tool_calls(text, &declared());
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    // --- parse_value corruption fixes ------------------------------------

    #[test]
    fn a_delimited_string_keeps_backslash_sequences_literally() {
        let text = r#"<|tool_call>call:write{content:<|"|>a\nb\tc\u0041<|"|>}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["content"], json!(r"a\nb\tc\u0041"));
    }

    #[test]
    fn a_json_quoted_string_still_decodes_surrogate_pair_escapes() {
        // The kept JSON-quoted arm: U+1F600 as a surrogate pair.
        let text = r#"<|tool_call>call:emoji{c:"\uD83D\uDE00"}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls[0].arguments["c"], json!("\u{1F600}"));
    }

    /// Each case's expected arguments follow llama.cpp's `gemma4-string` rule
    /// (`common/parsers/gemma4.cpp`: delimiter, `until(delimiter)`, delimiter) and
    /// `gemma4_to_json` (`common/chat-peg-parser.cpp`, the `STRING_CONTENT` branch escapes the
    /// content as a literal), so the decoded string is the raw text between the delimiters.
    /// The two cases that put a JSON-quoted string beside a delimited one are the exception: that
    /// is infr's own leniency (`parse_value`'s quote arm), and llama.cpp, whose `gemma4-value` has
    /// no JSON-quoted string, rejects those calls.
    fn gemma_string_cases() -> Vec<(String, Value)> {
        let d = STR_DELIM;
        let tricky = "a},b:[x]: <|tool_call>";
        vec![
            (
                format!(r#"call:bash{{command:{d}echo "hi" > C:\new{d}}}"#),
                json!({"command": r#"echo "hi" > C:\new"#}),
            ),
            (
                format!("call:w{{c:{d}line1\nline2{d}}}"),
                json!({"c": "line1\nline2"}),
            ),
            (format!("call:w{{c:{d}{d}}}"), json!({"c": ""})),
            (
                format!("call:w{{c:{d}{d},e:{d}x{d}}}"),
                json!({"c": "", "e": "x"}),
            ),
            (format!("call:w{{c:{d}ends{d}}}"), json!({"c": "ends"})),
            (
                format!(r#"call:w{{a:{d}x{d},b:"y"}}"#),
                json!({"a": "x", "b": "y"}),
            ),
            (
                format!(r#"call:w{{b:"y",a:{d}x"z{d}}}"#),
                json!({"a": "x\"z", "b": "y"}),
            ),
            (format!("call:w{{c:{d}\"{d}}}"), json!({"c": "\""})),
            (format!("call:w{{c:{d}{tricky}{d}}}"), json!({"c": tricky})),
            (
                format!("call:w{{{d}k, \"j{d}:{d}v{d}}}"),
                json!({"k, \"j": "v"}),
            ),
        ]
    }

    #[test]
    fn a_gemma_string_holds_quotes_and_backslashes_raw() {
        for (body, want) in gemma_string_cases() {
            let text = format!("<|tool_call>{body}<tool_call|>");
            let (clean, calls) = parse_tool_calls(&text);
            assert_eq!(calls.len(), 1, "{text}");
            assert_eq!(calls[0].arguments, want, "{text}");
            assert_eq!(clean, "", "{text}");
        }
    }

    #[test]
    fn a_delimited_key_is_read_raw() {
        let d = STR_DELIM;
        let text = format!("<|tool_call>call:f{{{d} a:b {d}:1,{d}x\"y{d}:{d}z{d}}}<tool_call|>");
        let (_, calls) = parse_tool_calls(&text);
        assert_eq!(calls[0].arguments, json!({" a:b ": 1, "x\"y": "z"}));
        // An unclosed key, or one with no colon after it, is no call.
        for bad in [
            format!("call:f{{{d}k:1}}"),
            format!("call:f{{{d}k{d}}}"),
            format!("call:f{{{d}k{d} :1}}"),
        ] {
            let (clean, calls) = parse_tool_calls(&format!("<|tool_call>{bad}<tool_call|>"));
            assert!(calls.is_empty(), "{bad}");
            assert!(clean.contains("call:f"), "{bad}");
        }
    }

    #[test]
    fn tool_call_close_inside_a_gemma_string_does_not_end_the_call() {
        let d = STR_DELIM;
        let text = format!("<|tool_call>call:w{{c:{d}a<tool_call|>b{d}}}<tool_call|>tail");
        let (clean, calls) = parse_tool_calls(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"c": "a<tool_call|>b"}));
        assert_eq!(clean, "tail");
    }

    #[test]
    fn an_unterminated_gemma_string_is_no_call_and_later_calls_fire() {
        let d = STR_DELIM;
        let text = format!(
            "<|tool_call>call:a{{c:{d}oops}}<tool_call|> mid <|tool_call>call:b{{c:{d}ok{d}}}<tool_call|>"
        );
        let (clean, calls) = parse_tool_calls(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "b");
        assert_eq!(calls[0].arguments, json!({"c": "ok"}));
        assert!(
            clean.contains("call:a"),
            "the broken block is shown: {clean:?}"
        );
    }

    #[test]
    fn pipe_block_end_skips_markers_inside_strings() {
        let d = STR_DELIM;
        let text = format!("x{d}<tool_call|>{d}<tool_call|>y");
        assert_eq!(
            pipe_block_end(&text, 1),
            Some(1 + 2 * d.len() + TC_CLOSE.len())
        );
        // Never closed: the first plain marker.
        let open = format!("a{d}b<tool_call|>c");
        assert_eq!(pipe_block_end(&open, 0), Some(1 + d.len() + 1));
        assert_eq!(pipe_block_end("no close", 0), None);
    }

    /// The incremental scan gives the answer `pipe_block_end` gives for the whole text, however
    /// the text arrived: closers and delimiters split across pushes, a string holding a closer, a
    /// delimiter never closed, no closer at all.
    #[test]
    fn pipe_end_agrees_with_pipe_block_end_at_every_split() {
        let d = STR_DELIM;
        for text in [
            format!("x{d}<tool_call|>{d}<tool_call|>y"),
            format!("a{d}b<tool_call|>c<tool_call|>"),
            format!("a{d}b<tool_call|>c{d}<tool_call|>"),
            "no close".to_owned(),
            "<tool_call|>".to_owned(),
            format!("{d}{d}{d}<tool_call|>"),
        ] {
            let want = pipe_block_end(&text, 0);
            for at in 0..=text.len() {
                let mut end = PipeEnd::new(0);
                let early = end.advance(&text[..at], false);
                if let Some(e) = early {
                    assert_eq!(Some(e), want, "{text:?} cut at {at}");
                }
                assert_eq!(end.advance(&text, true), want, "{text:?} cut at {at}");
            }
        }
    }

    #[test]
    fn parse_tool_calls_non_finite_becomes_string() {
        let text = r#"<|tool_call>call:f{a:inf,b:NaN}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls[0].arguments["a"], json!("inf"));
        assert_eq!(calls[0].arguments["b"], json!("NaN"));
    }

    #[test]
    fn parse_tool_calls_multibyte_key_preserved() {
        let text = r#"<|tool_call>call:f{café:<|"|>x<|"|>}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls[0].arguments["café"], json!("x"));
    }

    #[test]
    fn parse_tool_calls_dangling_opener_is_kept() {
        // Unterminated `<|tool_call>` (no close) makes no call, so it stays in `clean`.
        let text = "Answer text.<|tool_call>call:foo{x:1}";
        let (clean, calls) = parse_tool_calls(text);
        assert!(calls.is_empty());
        assert_eq!(clean, text);
    }

    // --- depth / scan-bound hardening ------------------------------------

    /// Deeply nested arguments must not recurse `parse_value` off the stack. In `infr serve`
    /// the model's output is steerable by the requesting client, so this body is one HTTP
    /// request away; without the ceiling it is a SIGSEGV that takes the whole process down.
    /// The call is dropped rather than reported with truncated arguments; like any block that
    /// does not parse, it stays in `clean`.
    #[test]
    fn parse_tool_calls_deeply_nested_object_is_rejected() {
        let depth = 50_000;
        let mut body = String::from("<|tool_call>call:x{");
        for _ in 0..depth {
            body.push_str("a:{");
        }
        body.push_str("}".repeat(depth + 1).as_str());
        body.push_str("<tool_call|>");

        let (clean, calls) = parse_tool_calls(&body);
        assert!(
            calls.is_empty(),
            "over-deep arguments must not yield a ToolCall, got {calls:?}"
        );
        assert_eq!(clean, body);
    }

    /// Same for arrays — `[` recurses through the other container arm, and a value that
    /// bailed without advancing the cursor there would spin the array loop forever, so this
    /// also pins that the rejection terminates rather than hangs.
    #[test]
    fn parse_tool_calls_deeply_nested_array_is_rejected() {
        let depth = 50_000;
        let mut body = String::from("<|tool_call>call:x{a:");
        body.push_str("[".repeat(depth).as_str());
        body.push_str("]".repeat(depth).as_str());
        body.push_str("}<tool_call|>");

        let (_, calls) = parse_tool_calls(&body);
        assert!(
            calls.is_empty(),
            "over-deep array arguments must not yield a ToolCall, got {calls:?}"
        );
    }

    /// Nesting that stays under the ceiling is untouched — the guard must not cost leniency
    /// for the one or two levels real tool schemas use.
    #[test]
    fn parse_tool_calls_moderate_nesting_still_parses() {
        let text = r#"<|tool_call>call:q{a:{b:{c:{d:[1,2,[3]]}}}}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["a"]["b"]["c"]["d"], json!([1, 2, [3]]));
    }

    /// A valueless entry (`{foo}`) followed by a colon somewhere later in the body must not
    /// make the key scan swallow everything up to that far-away colon. Before the bound the
    /// key came out as `foo} note` and the value parse resumed mid-token, producing a call
    /// that LOOKS well-formed but carries a garbage argument — worse than no parse, because
    /// the caller acts on it.
    #[test]
    fn parse_tool_calls_key_scan_stops_at_closing_brace() {
        let text = "<|tool_call>call:f{foo} note: see http://example.com<tool_call|>";
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(
            calls[0].arguments,
            json!({}),
            "no garbage key may be invented from text past the closing brace"
        );
    }

    /// The same bound at a `,`: a valueless entry is dropped and the following well-formed
    /// pair still parses, instead of the key scan running through the comma to a later colon.
    #[test]
    fn parse_tool_calls_key_scan_stops_at_comma() {
        let text = r#"<|tool_call>call:f{foo,bar:<|"|>ok<|"|>}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"bar": "ok"}));
    }

    /// The scan is quote-aware, so a quoted key containing `,` or `}` is still one key.
    #[test]
    fn parse_tool_calls_quoted_key_with_punctuation() {
        let text = r#"<|tool_call>call:f{"a,b}c":<|"|>v<|"|>}<tool_call|>"#;
        let (_, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, json!({"a,b}c": "v"}));
    }

    /// Quoted channel markers beside a parsed call stay in `clean` verbatim (channel stripping
    /// belongs to the channel-format splitter, not the tool-call parser).
    #[test]
    fn parse_tool_calls_keeps_quoted_channel_markers() {
        let text = "<|tool_call>call:f{}<tool_call|> mentioning <|channel> and <channel|> here";
        let (clean, calls) = parse_tool_calls(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(clean, " mentioning <|channel> and <channel|> here");
    }

    /// The traced parse gives the same clean text as the plain one, and each kept byte's origin
    /// in the reply: a gap the cut rewrote is the parser's own, and quoted channel markers survive
    /// with their original byte offsets.
    #[test]
    fn traced_parse_maps_kept_bytes_to_the_reply() {
        let reply = "A <tool_call>{\"name\": \"f\"}</tool_call>\tB<|channel>C";
        let (clean, calls) = parse_any_tool_calls_traced::<Origins>(reply, &declared());
        assert_eq!(calls.len(), 1);
        assert_eq!(
            (clean.text.clone(), calls),
            parse_any_tool_calls(reply, &declared())
        );
        assert_eq!(clean.text, "A B<|channel>C");
        let b = reply.find('B').unwrap();
        let mut expected = vec![Some(0), None];
        expected.extend((b..reply.len()).map(Some));
        assert_eq!(clean.origin, expected);
        for (i, o) in clean.origin.iter().enumerate() {
            if let Some(o) = o {
                assert_eq!(clean.text.as_bytes()[i], reply.as_bytes()[*o]);
            }
        }
    }

    #[test]
    fn remove_spans_matches_manual_removal() {
        assert_eq!(
            remove_spans("abcDEFghiJKLmno", vec![(3, 6), (9, 12)]),
            "abcghimno"
        );
        assert_eq!(remove_spans("hello", vec![]), "hello");
        assert_eq!(remove_spans("xyz", vec![(0, 3)]), "");
    }

    /// A cut between two gaps leaves one — the one holding a line break, else a single space —
    /// and a gap on one side only is kept, so removing a call never glues the words around it nor
    /// merges a paragraph or list item into the line before.
    #[test]
    fn remove_spans_keeps_one_gap_per_cut() {
        assert_eq!(remove_spans("A <c> B", vec![(2, 5)]), "A B");
        assert_eq!(remove_spans("A <c>\n\nB", vec![(2, 5)]), "A\n\nB");
        assert_eq!(
            remove_spans("Running: <c>\n\n- item", vec![(9, 12)]),
            "Running:\n\n- item"
        );
        assert_eq!(remove_spans("A\n<c>\n\nB", vec![(2, 5)]), "A\n\nB");
        assert_eq!(remove_spans("A  <c>   B", vec![(3, 6)]), "A B");
        assert_eq!(remove_spans("A<c> B", vec![(1, 4)]), "A B");
        assert_eq!(remove_spans("A <c>B", vec![(2, 5)]), "A B");
        assert_eq!(remove_spans("A<c>B", vec![(1, 4)]), "AB");
        assert_eq!(
            remove_spans("A <c> and <d> B", vec![(2, 5), (10, 13)]),
            "A and B"
        );
    }
}
