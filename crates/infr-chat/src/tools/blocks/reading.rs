//! What the blocks of a text are read as: which opener starts a call, and what a block that
//! makes none leaves to be read.

use std::ops::ControlFlow;

use super::super::object::{ObjectScan, objects_end};
use super::super::pipe::STR_DELIM;
use super::super::xml::{PARAM_CLOSE, PARAM_OPEN};
use super::super::{HERMES_CLOSE, HERMES_OPEN, TC_CLOSE, TC_OPEN, ToolCall};
use super::{CallBlocks, Opener};

const FUNCTION_OPEN: &str = "<function=";
const MARKERS: [&str; 4] = [HERMES_OPEN, HERMES_CLOSE, TC_OPEN, TC_CLOSE];

/// What a block's body writes.
pub enum Body {
    Call(ToolCall),
    /// No call: the block is text.
    Text,
    /// No call, and a string of it never ends: nothing after the block is read.
    OpenString,
}

/// What the reader found at an opener.
pub enum Found {
    /// A call, its block ending here.
    Call(ToolCall, usize),
    /// No call, at an opener that has a closer.
    Closed,
    /// No call, at an opener that has none.
    Open,
}

impl CallBlocks<'_> {
    /// Read the blocks from `from` on, front to back, the body of one that starts a call made of
    /// by `call_of`, which is told whether it is a `<|tool_call>` one. `found` is told of every
    /// opener come to, and may end the reading. Returns where openers were last looked for from,
    /// and whether the rest of the text is held by a block, so that nothing that follows the
    /// text is to be read either.
    pub fn read(
        &mut self,
        mut from: usize,
        mut call_of: impl FnMut(bool, &str) -> Body,
        mut found: impl FnMut(usize, Found) -> ControlFlow<()>,
    ) -> (usize, bool) {
        let text = self.text;
        let mut held = false;
        while let Some(opener) = self.opener(from) {
            let Some(start) = self.start(&opener) else {
                let what = if self.has_closer(&opener) {
                    Found::Closed
                } else {
                    Found::Open
                };
                if found(opener.at, what).is_break() {
                    break;
                }
                from = opener.body;
                continue;
            };
            let end = self.end(&opener);
            let mut open_string = false;
            if let Some(end) = end {
                let closer = if opener.is_pipe {
                    TC_CLOSE
                } else {
                    HERMES_CLOSE
                };
                match call_of(opener.is_pipe, &text[opener.body..end - closer.len()]) {
                    Body::Call(call) => {
                        if found(opener.at, Found::Call(call, end)).is_break() {
                            break;
                        }
                        from = end;
                        continue;
                    }
                    Body::Text => {}
                    Body::OpenString => open_string = true,
                }
            }
            let what = if end.is_some() {
                Found::Closed
            } else {
                Found::Open
            };
            if found(opener.at, what).is_break() {
                break;
            }
            match self.after(&opener, start, end) {
                Some(next) if !open_string => from = next,
                _ => {
                    held = true;
                    from = text.len();
                }
            }
        }
        (from, held)
    }

    /// Where the body of the block `opener` starts is, `None` where `opener` is prose that names a
    /// marker, and so owns no block.
    ///
    /// - A `<|tool_call>` owns a block where `call:` or `{` follows it, or a name holding no
    ///   whitespace or `<` and `{`, or where a [`STR_DELIM`] comes ahead of the next opener or
    ///   closer.
    /// - A `<tool_call>` owns a block where it has a `{` or a `<function=` ahead of the next opener
    ///   or closer, or opens as a body of a format not read here: a tag that is no marker and no
    ///   `<think>`, or a name alone on its line.
    fn start(&mut self, opener: &Opener) -> Option<usize> {
        let rest = &self.text[opener.body..];
        let (found, looked) = if opener.is_pipe {
            pipe_start(rest)
        } else {
            hermes_start(rest)
        };
        self.count(looked);
        found.map(|at| opener.body + at)
    }

    /// Whether any closer of its dialect follows `opener`.
    pub(super) fn has_closer(&mut self, opener: &Opener) -> bool {
        let text = self.text;
        let (dialect, closer) = if opener.is_pipe {
            (&mut self.pipe, TC_CLOSE)
        } else {
            (&mut self.hermes, HERMES_CLOSE)
        };
        let last = if let Some(last) = dialect.last_closer {
            last
        } else {
            let last = text.rfind(closer);
            dialect.last_closer = Some(last);
            self.count(text.len() - last.unwrap_or(0));
            last
        };
        last.is_some_and(|at| at >= opener.body)
    }

    /// Where reading goes on after a block that makes no call, `start` being where its body is
    /// read from ([`CallBlocks::start`]) and `end` where its closer ends. `None` where it holds
    /// the rest of the text, which is where its own end cannot be told:
    ///
    /// - A `<|tool_call>` block with no closer.
    /// - A JSON body ends at the first `</tool_call>` outside its strings. Where every closer
    ///   is inside one, or a `'` quotes a key or a value ([`ObjectScan`]), it has no end. Where
    ///   there is no closer at all, its objects are passed.
    /// - An XML body has no escapes. It is finished only where it ends in `</function>` with no
    ///   parameter left open, or in the `</parameter>` that closes its last one. Either may be the
    ///   closing markup a value holds in full, which nothing tells apart from the block's own.
    /// - A body of another format is finished only where it is a name alone or a single tag.
    ///
    /// An XML body or one of another format that is not finished, or has no closer, has no end.
    fn after(&mut self, opener: &Opener, start: usize, end: Option<usize>) -> Option<usize> {
        if opener.is_pipe {
            return end;
        }
        let text = self.text;
        if text[start..].starts_with('{') {
            let Some(end) = end else {
                let past = objects_end(text, start);
                self.count(past.unwrap_or(text.len()) - start);
                return past;
            };
            if !text[start..end - HERMES_CLOSE.len()].contains(['"', '\'']) {
                return Some(end);
            }
            let bytes = text.as_bytes();
            let mut scan = ObjectScan::opened();
            let close = (start + 1..text.len()).find(|&i| {
                if !scan.in_str && bytes[i..].starts_with(HERMES_CLOSE.as_bytes()) {
                    return true;
                }
                scan.feed(bytes[i]);
                false
            });
            self.count(close.unwrap_or(text.len()) - start);
            return close.map(|at| at + HERMES_CLOSE.len());
        }
        let end = end?;
        let body = text[start..end - HERMES_CLOSE.len()].trim_end();
        self.count(body.len());
        let finished = if body.starts_with(FUNCTION_OPEN) {
            let last = body.rfind(PARAM_OPEN);
            let closed =
                last.is_none_or(|open| body.rfind(PARAM_CLOSE).is_some_and(|close| close > open));
            closed
                && (body.ends_with("</function>")
                    || (last.is_some() && body.ends_with(PARAM_CLOSE)))
        } else {
            is_single_tag(body) || body.chars().all(is_name_char)
        };
        finished.then_some(end)
    }
}

/// Whether `c` may be part of the name of a tool that stands alone.
fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

/// Whether `body` is one tag and nothing else.
fn is_single_tag(body: &str) -> bool {
    body.strip_prefix('<')
        .and_then(|rest| rest.strip_suffix('>'))
        .is_some_and(|name| !name.contains(['<', '>']))
}

/// Whether `text` starts with a tag that is no marker and no `<think>`.
fn is_tag(text: &str) -> bool {
    text.strip_prefix('<')
        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_alphabetic()))
        && !text.starts_with(HERMES_OPEN)
        && !text.starts_with(TC_CLOSE)
        && !text.starts_with("<think>")
}

/// Whether `body`, a `<tool_call>` one past its leading whitespace, opens as a body of a format
/// not read here: a tag that is no marker, or a name followed by such a tag, by the closer or by
/// a line that does not go on as a body read here or another block.
fn opens_other_body(body: &str) -> bool {
    if is_tag(body) {
        return !body.starts_with(FUNCTION_OPEN);
    }
    if !body.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        return false;
    }
    let after = body.trim_start_matches(is_name_char);
    let line = after.trim_start_matches([' ', '\t', '\r']);
    let next = line.trim_start();
    let read_here = next.starts_with('{') || next.starts_with(FUNCTION_OPEN);
    if line.starts_with('\n') {
        let block = next.starts_with(HERMES_OPEN) || next.starts_with(TC_OPEN);
        !read_here && !block && !next.is_empty()
    } else {
        line.starts_with(HERMES_CLOSE) || (is_tag(line) && !read_here)
    }
}

/// Where the arguments of the call a `<|tool_call>` body starts are, and the bytes looked
/// through to tell.
fn pipe_start(body: &str) -> (Option<usize>, usize) {
    let name = body.trim_start();
    if name.starts_with("call:") || name.starts_with('{') {
        let at = body.len() - name.len();
        return (Some(at), at);
    }
    let lead = body.len() - name.len();
    if let Some(stop) = name.find(|c: char| c == '{' || c == '<' || c.is_whitespace())
        && stop > 0
        && name[stop..].trim_start().starts_with('{')
    {
        return (Some(lead), lead + stop);
    }
    for (at, _) in body.match_indices('<') {
        let rest = &body[at..];
        if rest.starts_with(STR_DELIM) {
            return (Some(lead), at);
        }
        if MARKERS.iter().any(|m| rest.starts_with(m)) {
            return (None, at);
        }
    }
    (None, body.len())
}

/// [`pipe_start`] for a `<tool_call>` body: its start where it opens as a body of a format not
/// read here, else its first `{` or `<function=`, unless an opener or a closer comes first.
fn hermes_start(body: &str) -> (Option<usize>, usize) {
    let rest = body.trim_start();
    let lead = body.len() - rest.len();
    if opens_other_body(rest) {
        return (Some(lead), lead);
    }
    for (at, _) in body.match_indices(['{', '<']) {
        let rest = &body[at..];
        if rest.starts_with('{') || rest.starts_with(FUNCTION_OPEN) {
            return (Some(at), at);
        }
        if MARKERS.iter().any(|m| rest.starts_with(m)) {
            return (None, at);
        }
    }
    (None, body.len())
}

#[cfg(test)]
#[path = "reading_tests.rs"]
mod tests;
