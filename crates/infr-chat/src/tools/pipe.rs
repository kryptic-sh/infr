//! The pipe-marker dialect, `<|tool_call>…<tool_call|>`: where a block ends and what it says.
//!
//! Reference for it (Gemma 4): llama.cpp's `common/parsers/gemma4.cpp` (the grammar) and
//! `gemma4_to_json` in `common/chat-peg-parser.cpp` (how its tree becomes JSON).

use serde_json::Value;

use super::trace::{remove_spans_traced, Trace, Traced};
use super::{ensure_object, ToolCall};

// Regex-free: scan for literal open/close delimiters.
pub(crate) const TC_OPEN: &str = "<|tool_call>";
pub(crate) const TC_CLOSE: &str = "<tool_call|>";
/// Gemma 4's string delimiter. What lies between two of them is the string, verbatim: no escape
/// is decoded and a `"` is just a character.
pub(super) const STR_DELIM: &str = "<|\"|>";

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
pub(super) fn parse_value(s: &[u8], mut i: usize, depth: usize) -> Option<(Value, usize)> {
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

/// Find all `<|tool_call>…<tool_call|>` blocks, parse them, and return:
/// - `clean`: the input text with every block that parsed removed. A block that does not parse (or
///   has no closing marker) stays in `clean` verbatim, as in
///   [`parse_hermes_tool_calls`](super::parse_hermes_tool_calls).
///   Whitespace is kept, except that where a removed block had whitespace on both sides only one
///   gap survives (see [`parse_hermes_tool_calls`](super::parse_hermes_tool_calls)).
/// - the parsed [`ToolCall`] list.
///
/// A `<|"|>`-delimited string argument is taken raw (see `parse_value`), and a block whose
/// string is never closed makes no call (it stays in `clean`).
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let (clean, calls) = parse_tool_calls_traced(text, &());
    (clean.text, calls)
}

/// [`parse_tool_calls`], carrying `origin` (the trace of `text`) along to the clean text.
pub(super) fn parse_tool_calls_traced<O: Trace>(
    text: &str,
    origin: &O,
) -> (Traced<O>, Vec<ToolCall>) {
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
