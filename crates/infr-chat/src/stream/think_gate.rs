//! Which `<think>` in a reply opens its reasoning. With thinking on for the request, the first one
//! that is not argument text of a tool call: a coding agent writing a file that contains `<think>`
//! puts it inside the call's JSON or XML, and reading it as the reasoning opener would split the
//! call apart. With thinking off, only a `<think>` the reply opens with (after whitespace): the
//! template already closed the empty block, so one after content has started is prose.

use super::{BareHead, BareJson, Cursor};
use crate::tools::{HERMES_CLOSE, HERMES_OPEN, PipeEnd, TC_CLOSE, TC_OPEN};

pub(super) const THINK_OPEN: &str = "<think>";

/// What a reply may begin with before its first real character.
pub const LEADING_WS: [char; 4] = [' ', '\n', '\t', '\r'];

/// Whether `text` opens with `<think>` (after whitespace), as the one `<think>` a reply with
/// thinking off may have: where it sits, or that it cannot (yet) be a `<think>`.
pub enum LeadingThink {
    /// Only whitespace, or a prefix of `<think>`, has arrived: undecided.
    Pending,
    At(usize),
    No,
}

pub fn leading_think(text: &str) -> LeadingThink {
    let rest = text.trim_start_matches(LEADING_WS);
    if rest.starts_with(THINK_OPEN) {
        LeadingThink::At(text.len() - rest.len())
    } else if THINK_OPEN.starts_with(rest) {
        LeadingThink::Pending
    } else {
        LeadingThink::No
    }
}

/// A tool-call block (or the leading JSON object) the reply is inside of, waiting for its closer.
enum Block {
    /// Nothing decided: only whitespace has arrived.
    Start,
    /// Outside every block: the next `<think>` or tool opener from `from` decides.
    Free,
    /// The leading JSON object, opened at this offset.
    Object(usize),
    /// A `<tool_call>` block whose body starts here, and the search for its closer.
    Hermes(usize, Cursor),
    /// A `<|tool_call>` block whose body starts here, and the scan for its closer.
    Pipe(usize, PipeEnd),
}

/// Finds the reasoning opener of a reply as it streams, forward only, so the work over a whole
/// reply stays linear. A `<think>` inside a tool-call block that closes is argument text and is
/// skipped. A block that never closes gates nothing once the reply ends, on the final flush:
/// its first `<think>` opens the reasoning (a call cut off by `max_tokens` could not fire anyway).
/// While a block is still open the answer is `None`: waiting loses nothing, because the stream
/// already holds everything from a tool opener on.
///
/// The cost: a tool opener with no closer (prose quoting `<tool_call>`, say) holds back the reasoning
/// after it until the final flush, where it comes out in the same order. Telling prose from a call
/// that is still being written needs the closer, which has not arrived.
///
/// Every cursor here is the gate's own: [`Cursor::find_from`] answers with any cached hit at or
/// after its start, so sharing the content region's cursors would move the content's tool opener.
pub(super) struct ThinkGate {
    /// Thinking is on for the request: a `<think>` later in the reply may open reasoning. Off, only
    /// the reply's leading one does ([`leading_think`]), and the block scan below is not needed.
    thinking: bool,
    /// Thinking off and the reply began with something else: no `<think>` of it ever opens.
    settled_none: bool,
    /// The accepted opener, once found: it never changes.
    latched: Option<usize>,
    block: Block,
    /// Everything before is settled: no opener is looked for there.
    from: usize,
    bare: BareJson,
    think: Cursor,
    hermes: Cursor,
    pipe: Cursor,
}

impl ThinkGate {
    pub(super) fn new(thinking: bool) -> Self {
        Self {
            thinking,
            settled_none: false,
            latched: None,
            block: Block::Start,
            from: 0,
            bare: BareJson::default(),
            think: Cursor::default(),
            hermes: Cursor::default(),
            pipe: Cursor::default(),
        }
    }

    /// Where the accepted opener sits, if one has been found.
    pub(super) fn opened_at(&self) -> Option<usize> {
        self.latched
    }

    /// The offset of the reply's reasoning opener, `None` while there is none (yet). `tools` is
    /// the request's declared tools: without them no call is parsed, so no block gates anything.
    pub(super) fn open(
        &mut self,
        raw: &str,
        tools: Option<&crate::ToolSchemas>,
        final_flush: bool,
    ) -> Option<usize> {
        if let Some(at) = self.latched {
            return Some(at);
        }
        if !self.thinking {
            if self.settled_none {
                return None;
            }
            match leading_think(&raw[self.from..]) {
                LeadingThink::At(at) => self.latched = Some(self.from + at),
                LeadingThink::No => self.settled_none = true,
                // Whitespace already read is not read again.
                LeadingThink::Pending => {
                    let rest = raw[self.from..].trim_start_matches(LEADING_WS);
                    self.from = raw.len() - rest.len();
                }
            }
            return self.latched;
        }
        let Some(tools) = tools else {
            self.latched = self.think.find(raw, THINK_OPEN);
            return self.latched;
        };
        let found = self.scan(raw, tools, final_flush);
        self.latched = found;
        found
    }

    fn scan(&mut self, raw: &str, tools: &crate::ToolSchemas, final_flush: bool) -> Option<usize> {
        loop {
            match &mut self.block {
                Block::Start => {
                    // A reply that opens with `{` gates its whole first object, call or not,
                    // so what is a call does not depend on how the reply was chunked.
                    self.bare.open(raw, 0, tools);
                    match (self.bare.end, self.bare.head) {
                        (Some(end), _) => {
                            self.from = end;
                            self.block = Block::Free;
                        }
                        (None, BareHead::Open(at)) => self.block = Block::Object(at),
                        (None, BareHead::Pending) => return None,
                        (None, _) => self.block = Block::Free,
                    }
                }
                Block::Object(at) => {
                    let at = *at;
                    self.bare.open(raw, 0, tools);
                    match self.bare.end {
                        Some(end) => {
                            self.from = end;
                            self.block = Block::Free;
                        }
                        None => return self.unclosed(raw, at + 1, final_flush),
                    }
                }
                Block::Hermes(body, closer) => {
                    let body = *body;
                    match closer.find_from(raw, HERMES_CLOSE, body) {
                        Some(at) => {
                            self.from = at + HERMES_CLOSE.len();
                            self.block = Block::Free;
                        }
                        None => return self.unclosed(raw, body, final_flush),
                    }
                }
                Block::Pipe(body, end) => {
                    let body = *body;
                    match end.advance(raw, final_flush) {
                        Some(at) => {
                            self.from = at + TC_CLOSE.len();
                            self.block = Block::Free;
                        }
                        None => return self.unclosed(raw, body, final_flush),
                    }
                }
                Block::Free => {
                    let think = self.think.find_from(raw, THINK_OPEN, self.from);
                    let hermes = self.hermes.find_from(raw, HERMES_OPEN, self.from);
                    let pipe = self.pipe.find_from(raw, TC_OPEN, self.from);
                    // A complete `<think>` means every byte before it has arrived, and the
                    // openers cannot overlap it, so one that is earlier is already in `raw`.
                    match (think, hermes, pipe) {
                        (Some(t), h, p) if h.is_none_or(|h| t < h) && p.is_none_or(|p| t < p) => {
                            return Some(t);
                        }
                        (_, Some(h), p) if p.is_none_or(|p| h < p) => {
                            let body = h + HERMES_OPEN.len();
                            self.from = body;
                            self.block = Block::Hermes(body, Cursor::default());
                        }
                        (_, _, Some(p)) => {
                            let body = p + TC_OPEN.len();
                            self.from = body;
                            self.block = Block::Pipe(body, PipeEnd::new(body));
                        }
                        _ => return None,
                    }
                }
            }
        }
    }

    /// A block with no closer: on the final flush none is coming, so its first `<think>` opens the
    /// reasoning as it would with no gate; before then the block may still close.
    fn unclosed(&self, raw: &str, body: usize, final_flush: bool) -> Option<usize> {
        if !final_flush {
            return None;
        }
        raw[body..].find(THINK_OPEN).map(|at| body + at)
    }
}
