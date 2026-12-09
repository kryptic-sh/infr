//! Streaming reasoning/content splitter — THE single place model output is separated into
//! reasoning vs answer (vs tool calls) as it streams. `infr run` (display styling), `infr serve`
//! (OpenAI deltas) and the history stripper all consume this module, so every thinking model is
//! exposed the same way on every surface; a new reasoning format (e.g. channel markers) lands
//! here once and everywhere at once.

pub(crate) mod think_gate;

use think_gate::{leading_think, LeadingThink, ThinkGate, LEADING_WS};

/// Does this rendered prompt end with a `<think>` PREFILL (the template opened the reasoning
/// block itself — Qwen3.5 style — so the model's output starts MID-reasoning with only
/// the close marker)? Callers inject a synthetic `"<think>"` piece at the head of the stream when
/// this is true, so the streaming splitter, the display styler and the history stripper all see a
/// well-formed block through the one shared grammar.
pub fn prompt_prefills_think(prompt: &str) -> bool {
    prompt.trim_end().ends_with("<think>")
}

/// A streamed piece of a response.
#[derive(Clone, Debug)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall {
        name: String,
        arguments: String,
    },
    /// One sampled token's log probability, emitted just before the [`Delta::Content`] that
    /// carries its token's text, so a streaming server can attach it to that chunk. Only answer
    /// tokens get one: a token whose text is reasoning, a `<think>` marker or a parsed tool call
    /// is not part of `content`, and its entry is dropped.
    Logprob(crate::TokenLogprob),
}

/// Incremental splitter for the streaming server path. Accumulates the raw decoded text and, on each
/// piece, emits the newly-stable Reasoning (`<think>…</think>`) and Content deltas — holding back a
/// marker-length tail so a partial `<think>`/`</think>`/`<tool_call>` marker is never emitted. Once a
/// tool-call opener appears (and tool calls are allowed) it stops streaming content — matching every
/// dialect `finish()` parses (Hermes `<tool_call>`, the pipe form `<|tool_call>`, and a Llama-3
/// bare-JSON `{…}` body), so non-Hermes calls can't leak as content while also firing as a ToolCall.
/// `finish()` flushes the held-back tails and parses the buffered tool call(s) into ToolCall deltas.
/// A `<think>` inside a tool call's arguments is argument text, not a reasoning opener.
pub struct ChatStream {
    raw: String,
    sent_r: usize, // reasoning bytes already emitted (offset within the reasoning region)
    sent_c: usize, // content bytes already emitted (offset within the content region)
    // Content before a `<think>` that does not open the reply, fixed once the opener is seen:
    // `(stop, end)`, where `stop` is a tool-call opener in it (or `end`), and how much of it has
    // been emitted.
    lead: Option<(usize, usize)>,
    sent_lead: usize,
    // The whitespace the content emitted so far ends in (empty when it ends in a word), or `None`
    // before any content: what a removed call's leading gap is judged against.
    shown_gap: Option<String>,
    // The request's declared tools, or `None` when tool calls are not parsed at all.
    tools: Option<crate::ToolSchemas>,
    // Per-marker cursors so `emit` doesn't re-`find` from offset 0 over the whole buffer on every
    // pushed piece (that was O(n²) across a response). Each caches the first hit once found and
    // otherwise resumes scanning from the previously-scanned tail.
    /// Thinking is on for the request ([`ChatStream::new`]).
    thinking: bool,
    think_gate: ThinkGate,
    cur_think_close: Cursor,
    cur_tool: Cursor,  // Hermes/Qwen `<tool_call>`
    cur_pipe: Cursor,  // gemma4/E2B/DG `<|tool_call>`
    cur_final: Cursor, // channel-format `<channel|>`
    bare: BareJson,
    /// Token log probabilities waiting for the content delta that carries their text.
    logprobs: Vec<TokenSpan>,
}

/// The bytes of [`ChatStream::raw`] one group of sampled tokens produced, with their log
/// probabilities.
#[derive(Clone, Debug)]
struct TokenSpan {
    start: usize,
    end: usize,
    lps: Vec<crate::TokenLogprob>,
}

/// Incremental scan for a bare-JSON tool call at the head of a content region: skips leading
/// whitespace, then tracks brace depth outside JSON strings until the first object closes. Each
/// call scans only the bytes appended since the last, so streaming stays linear in the reply.
#[derive(Default)]
struct BareJson {
    cs: Option<usize>, // the region start this state describes
    scanned: usize,
    head: BareHead,
    scan: ObjectScan,
    /// Just past the first object's closing brace, once it has closed (a call or not).
    end: Option<usize>,
}

/// Brace tracking for one JSON object, outside strings, a byte at a time.
#[derive(Default)]
struct ObjectScan {
    depth: usize,
    in_str: bool,
    esc: bool,
}

impl ObjectScan {
    /// The state just after an object's opening `{`.
    fn opened() -> Self {
        Self {
            depth: 1,
            ..Self::default()
        }
    }

    /// Take the next byte of the object; `true` when it is the brace that closes it.
    fn feed(&mut self, b: u8) -> bool {
        if self.in_str {
            match b {
                _ if self.esc => self.esc = false,
                b'\\' => self.esc = true,
                b'"' => self.in_str = false,
                _ => {}
            }
            return false;
        }
        match b {
            b'"' => self.in_str = true,
            b'{' => self.depth += 1,
            b'}' => {
                self.depth -= 1;
                return self.depth == 0;
            }
            _ => {}
        }
        false
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
enum BareHead {
    /// Only whitespace so far.
    #[default]
    Pending,
    /// The region opens with `{` at this offset and the object has not closed yet.
    Open(usize),
    /// The first object closed and parses as a call; held until `finish` decides.
    Call(usize),
    /// Not a bare-JSON call: no leading `{`, or its first object is not a call.
    No,
}

impl BareJson {
    /// Where the region at `cs` opens a possible bare-JSON call, or `None` once it cannot be one.
    fn open(&mut self, raw: &str, cs: usize, tools: &crate::ToolSchemas) -> Option<usize> {
        if self.cs != Some(cs) {
            *self = Self {
                cs: Some(cs),
                scanned: cs,
                ..Self::default()
            };
        }
        let bytes = raw.as_bytes();
        while self.scanned < bytes.len() {
            let i = self.scanned;
            let b = bytes[i];
            self.scanned += 1;
            match self.head {
                BareHead::Pending => match b {
                    b' ' | b'\n' | b'\t' | b'\r' => {}
                    b'{' => {
                        self.head = BareHead::Open(i);
                        self.scan = ObjectScan::opened();
                    }
                    _ => self.head = BareHead::No,
                },
                BareHead::Open(start) => {
                    if self.scan.feed(b) {
                        // A call must be the whole region, so the first object decides: one
                        // that is not a call (not naming a declared tool, say) means none is
                        // coming.
                        self.end = Some(i + 1);
                        let call = crate::tools::parse_bare_json_call(&raw[start..=i], tools);
                        self.head = if call.is_some() {
                            BareHead::Call(start)
                        } else {
                            BareHead::No
                        };
                    }
                }
                BareHead::Call(_) | BareHead::No => {
                    self.scanned = bytes.len();
                }
            }
        }
        match self.head {
            BareHead::Open(i) | BareHead::Call(i) => Some(i),
            BareHead::Pending | BareHead::No => None,
        }
    }
}

/// A forward-only search for a fixed `needle` in an append-only buffer: once the needle is found its
/// byte offset is cached; until then, each call resumes scanning from just before the previously
/// scanned tail (so a needle straddling the append boundary is still caught).
#[derive(Default)]
struct Cursor {
    off: Option<usize>,
    scanned: usize,
}

impl Cursor {
    fn find(&mut self, raw: &str, needle: &str) -> Option<usize> {
        self.find_from(raw, needle, 0)
    }

    /// [`Cursor::find`] for hits at or after `from` only. A cached hit below `from` is dropped and
    /// the search resumes at `from`: latching it would answer "no hit" forever after, which is how a
    /// `<tool_call>` quoted in the reasoning hid the real call in the content region.
    fn find_from(&mut self, raw: &str, needle: &str, from: usize) -> Option<usize> {
        match self.off {
            Some(p) if p >= from => return Some(p),
            Some(_) => {
                self.off = None;
                self.scanned = from;
            }
            None => {}
        }
        let mut start = self
            .scanned
            .saturating_sub(needle.len().saturating_sub(1))
            .max(from);
        while start > from && !raw.is_char_boundary(start) {
            start -= 1;
        }
        if let Some(p) = raw[start..].find(needle) {
            self.off = Some(start + p);
        }
        self.scanned = raw.len();
        self.off
    }
}

impl ChatStream {
    /// A splitter that parses tool calls against `tools` (the request's declared tools), or none
    /// at all with `None` (no tools offered, or `tool_choice: "none"`). `thinking` is whether
    /// thinking is on for the request (`thinking_enabled`, which the prompt was rendered with):
    /// on, a `<think>` anywhere in the reply may open reasoning; off, only one the reply opens
    /// with does, because the template closed the reasoning block and a later one is prose.
    pub fn new(tools: Option<crate::ToolSchemas>, thinking: bool) -> Self {
        Self {
            raw: String::new(),
            sent_r: 0,
            sent_c: 0,
            lead: None,
            sent_lead: 0,
            shown_gap: None,
            tools,
            thinking,
            think_gate: ThinkGate::new(thinking),
            cur_think_close: Cursor::default(),
            cur_tool: Cursor::default(),
            cur_pipe: Cursor::default(),
            cur_final: Cursor::default(),
            bare: BareJson::default(),
            logprobs: Vec::new(),
        }
    }

    /// [`push`](Self::push) with the log probabilities of the tokens that produced `piece`. The
    /// entries ride, ahead of it, the first content delta that carries any of the piece's text.
    /// While streaming, a delta does not split the piece — the splitter backs its safe end up to
    /// the piece's start — so a chunk's `content` and `logprobs.content` describe the same tokens.
    /// A piece that straddles a region's end (a reasoning or tool-call marker) is split there, and
    /// its entries ride the part that is content. The piece is the unit because only the decoder
    /// knows how its tokens' bytes became text.
    pub fn push_with_logprobs(
        &mut self,
        piece: &str,
        logprobs: Vec<crate::TokenLogprob>,
        on_delta: &mut dyn FnMut(Delta),
    ) {
        let start = self.raw.len();
        self.raw.push_str(piece);
        if !logprobs.is_empty() && !piece.is_empty() {
            self.logprobs.push(TokenSpan {
                start,
                end: self.raw.len(),
                lps: logprobs,
            });
        }
        self.emit(false, on_delta);
    }

    /// How many token groups are waiting for their content delta.
    #[cfg(test)]
    fn queued_logprobs(&self) -> usize {
        self.logprobs.len()
    }

    pub fn push(&mut self, piece: &str, on_delta: &mut dyn FnMut(Delta)) {
        self.raw.push_str(piece);
        self.emit(false, on_delta);
    }

    /// Flush the held-back tails (no marker can still be forming) and settle every stretch that
    /// streaming held back from a tool-call opener: its calls fire, or it is emitted as content
    /// when it holds none.
    pub fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        self.emit(true, on_delta);
        // What is left never reached `content` (reasoning, a marker, a parsed-away call).
        self.logprobs.clear();
    }

    /// The earliest tool-call opener at/after `cs`, across every dialect `finish()` parses — Hermes
    /// `<tool_call>`, the pipe form `<|tool_call>`, and (when the content region begins with `{`) a
    /// Llama-3 bare-JSON call. Returns `None` when tools aren't allowed or no opener is present, so
    /// the content region runs to the buffer end. Matching `finish()`'s dialect set here is what
    /// stops non-Hermes calls from leaking as `Delta::Content` while also firing as `Delta::ToolCall`.
    ///
    /// When the region opens with `{` (after optional whitespace), openers inside that leading JSON
    /// object are ignored — matching [`ThinkGate`], which gates the same leading object:
    /// - while streaming, a still-open leading `{` (or a closed object that parses as a bare-JSON
    ///   call) is held from `{` until it settles;
    /// - once a leading object closes and is not a bare-JSON call (or on `final_flush`, is followed
    ///   by trailing text so it cannot be a whole-region bare-JSON call), marked openers are
    ///   searched only from after the object's closing `}`;
    /// - on `final_flush`, a leading `{` that never closed is not a call and every byte after it
    ///   lies inside that unclosed object, so no opener inside it starts a held stretch.
    fn tool_open_at(&mut self, cs: usize, final_flush: bool) -> Option<usize> {
        let tools = self.tools.as_ref()?;
        const TL: &str = "<tool_call>";
        const PIPE: &str = "<|tool_call>";
        if let Some(i) = self.bare.open(&self.raw, cs, tools) {
            if !final_flush || crate::tools::parse_bare_json_call(&self.raw[i..], tools).is_some() {
                return Some(i);
            }
            self.bare.end?;
        }
        let from = self.bare.end.unwrap_or(cs);
        let hermes = self.cur_tool.find_from(&self.raw, TL, from);
        let pipe = self.cur_pipe.find_from(&self.raw, PIPE, from);
        [hermes, pipe].into_iter().flatten().min()
    }

    fn emit(&mut self, final_flush: bool, on_delta: &mut dyn FnMut(Delta)) {
        let mut logprobs = std::mem::take(&mut self.logprobs);
        self.emit_with(final_flush, on_delta, &mut logprobs);
        self.logprobs = logprobs;
    }

    fn emit_with(
        &mut self,
        final_flush: bool,
        on_delta: &mut dyn FnMut(Delta),
        logprobs: &mut Vec<TokenSpan>,
    ) {
        const TO: &str = "<think>";
        const TC: &str = "</think>";
        // Channel-format head (E2B/gpt-oss: `<|channel>thought…<channel|>answer`): reasoning runs
        // from after the thought marker to the final-answer marker, content after it. While the
        // head could still be a forming marker, hold everything back.
        const FINAL: &str = "<channel|>";
        if let Some(hm) = channel_thought_head(&self.raw) {
            let (r_end, hold, c_start) = match self.cur_final.find(&self.raw, FINAL) {
                Some(f) => (f, false, Some(f + FINAL.len())),
                None => (self.raw.len(), !final_flush, None),
            };
            emit_region(
                &self.raw,
                hm,
                r_end,
                hold,
                &mut self.sent_r,
                true,
                on_delta,
                logprobs,
            );
            if let Some(cs) = c_start {
                self.emit_content(cs, final_flush, on_delta, logprobs);
            }
            return;
        }
        if !final_flush
            && CHANNEL_THOUGHT.iter().any(|m| {
                m.as_bytes()
                    .starts_with(&self.raw.as_bytes()[..self.raw.len().min(m.len())])
            })
            && self.raw.len() < CHANNEL_THOUGHT[0].len()
        {
            return; // head could still become a channel marker — hold
        }
        // The first `<think>` that is not argument text of a tool call (see [`ThinkGate`]).
        let think_open = self
            .think_gate
            .open(&self.raw, self.tools.as_ref(), final_flush);
        // Only a closer after the opener closes the reasoning. One with no opener before it is
        // text: content already streamed cannot be taken back as reasoning, so reading it any
        // other way would make the reply depend on how its text was chunked.
        let think_close =
            think_open.and_then(|to| self.cur_think_close.find_from(&self.raw, TC, to + TO.len()));
        // Content before a `<think>` later in the reply. Until the opener arrives it streamed as
        // the content region at offset 0, so that region's progress carries over; its end is then
        // fixed, and streaming stops at a tool-call opener in it.
        let lead = think_open.map(|to| match self.lead {
            Some(lead) => lead,
            None => {
                self.sent_lead = std::mem::take(&mut self.sent_c);
                // The streaming rule even on the final flush: a held opener is judged by
                // `settle_held` on the lead-in alone, never with the `<think>` text after it.
                let stop = match to {
                    0 => 0,
                    _ => self.tool_open_at(0, false).map_or(to, |t| t.min(to)),
                };
                self.lead = Some((stop, to));
                (stop, to)
            }
        });
        if let Some((stop, end)) = lead {
            let unsent = self.sent_lead < end;
            let from = self.sent_lead;
            emit_region(
                &self.raw,
                0,
                stop,
                false,
                &mut self.sent_lead,
                false,
                on_delta,
                logprobs,
            );
            note_shown(&mut self.shown_gap, &self.raw[from..self.sent_lead]);
            // The lead-in ends at `<think>`, so a stretch held at an opener in it is complete the
            // moment the opener arrives: settle it now, ahead of the reasoning that follows it.
            // Content follows after the reasoning, so its end is not the reply's.
            if let (true, Some(tools)) = (unsent && stop < end, &self.tools) {
                settle_held(
                    &self.raw[stop..end],
                    Rules {
                        tools,
                        thinking: self.thinking,
                    },
                    &mut self.shown_gap,
                    false,
                    on_delta,
                    logprobs,
                    stop,
                );
                self.sent_lead = end;
            }
        }
        // Reasoning region: between `<think>` and `</think>` (or end, while still thinking).
        if let Some(to) = think_open {
            let rs = to + TO.len();
            let (r_end, hold) = match think_close {
                Some(tc) => (tc, false),
                None => (self.raw.len(), !final_flush),
            };
            emit_region(
                &self.raw,
                rs,
                r_end,
                hold,
                &mut self.sent_r,
                true,
                on_delta,
                logprobs,
            );
        }
        // Content region: after `</think>` (or from the start when there's no `<think>` at all), up to
        // a tool-call opener (whose block is buffered, not streamed) or the end.
        let c_start = match think_close {
            Some(tc) => Some(tc + TC.len()),
            None if think_open.is_none() => Some(0),
            None => None,
        };
        if let Some(cs) = c_start {
            self.emit_content(cs, final_flush, on_delta, logprobs);
        }
    }

    /// Stream the content region starting at `cs` up to its first tool-call opener. On the final
    /// flush the stretch from that opener on is settled ([`settle_held`]).
    fn emit_content(
        &mut self,
        cs: usize,
        final_flush: bool,
        on_delta: &mut dyn FnMut(Delta),
        logprobs: &mut Vec<TokenSpan>,
    ) {
        let tool_open = self.tool_open_at(cs, final_flush).filter(|&t| t >= cs);
        let (c_end, hold) = match tool_open {
            Some(t) => (t, false),
            None => (self.raw.len(), !final_flush),
        };
        let from = cs + self.sent_c;
        emit_region(
            &self.raw,
            cs,
            c_end,
            hold,
            &mut self.sent_c,
            false,
            on_delta,
            logprobs,
        );
        note_shown(&mut self.shown_gap, &self.raw[from..cs + self.sent_c]);
        if let (true, Some(t), Some(tools)) = (final_flush, tool_open, &self.tools) {
            settle_held(
                &self.raw[t..],
                Rules {
                    tools,
                    thinking: self.thinking,
                },
                &mut self.shown_gap,
                true,
                on_delta,
                logprobs,
                t,
            );
        }
    }
}

/// What a held stretch is read by: the request's declared tools and whether thinking is on.
#[derive(Clone, Copy)]
struct Rules<'a> {
    tools: &'a crate::ToolSchemas,
    thinking: bool,
}

/// Settle a stretch streaming held back from a tool-call opener, in textual order. A `<think>`
/// span in it is reasoning, not content, and goes out as such where it sits, except one inside a
/// call's arguments, which is the call's ([`reasoning_spans`]). Every call in the
/// rest fires (after the stretch's text), and what is not a call is emitted as content verbatim:
/// prose around the calls, and any block that did not parse (see
/// [`crate::parse_hermes_tool_calls`]) — nothing the model wrote is dropped, and a stretch with no
/// call is emitted byte for byte.
///
/// Whitespace is touched only at an edge a removed call left (between two calls the parser itself
/// leaves one gap). A call that opens a text span leaves the gap after it judged against what the
/// reader already has (`shown_gap`, kept up to date here): nothing shown yet, or a gap there
/// already, and it goes — unless it holds a line break the shown gap lacks. A call that closes the
/// stretch's last text span at the end of the reply (`at_end`) takes the whitespace after it too.
fn settle_held(
    held: &str,
    rules: Rules<'_>,
    shown_gap: &mut Option<String>,
    at_end: bool,
    on_delta: &mut dyn FnMut(Delta),
    logprobs: &mut Vec<TokenSpan>,
    base: usize,
) {
    let Rules { tools, thinking } = rules;
    let mut fired = Vec::new();
    let spans = reasoning_spans(held, thinking);
    // Only the stretch's last text span can end the reply; an earlier one is followed by more.
    let last_text = spans.iter().rposition(|s| matches!(s, Span::Text(..)));
    for (i, span) in spans.into_iter().enumerate() {
        let (at, text) = match span {
            Span::Reasoning(r) => {
                if !r.is_empty() {
                    on_delta(Delta::Reasoning(r.to_owned()));
                }
                continue;
            }
            Span::Text(off, t) => (base + off, t),
        };
        // Dialect-aware: hermes JSON + qwen3.5/3.6 XML + gemma pipe-marker + llama3 bare JSON
        // (hermes-only here silently dropped every non-qwen3 model's calls over serve). The
        // parse records where kept bytes came from only when there are entries to place.
        let (clean, calls) = if logprobs.is_empty() {
            let (clean, calls) = crate::tools::parse_any_tool_calls_traced::<()>(text, tools);
            (
                crate::tools::Traced {
                    text: clean.text,
                    origin: crate::tools::Origins::new(),
                },
                calls,
            )
        } else {
            crate::tools::parse_any_tool_calls_traced::<crate::tools::Origins>(text, tools)
        };
        let content = if calls.is_empty() {
            // Emitted verbatim, so the entries of the tokens it holds ride it.
            if !text.is_empty() {
                emit_logprobs(
                    logprobs,
                    |s| s.start < at + text.len() && s.end > at,
                    on_delta,
                );
            }
            text
        } else {
            let (opens_with_cut, closes_with_cut) = cut_edges(text, &clean.text);
            let (mut lo, mut hi) = (0, clean.text.len());
            if opens_with_cut {
                let rest = clean.text.trim_start();
                let gap = &clean.text[..clean.text.len() - rest.len()];
                let keep = match shown_gap.as_deref() {
                    None => false,
                    Some("") => true,
                    Some(shown) => gap.contains('\n') && !shown.contains('\n'),
                };
                if !keep {
                    lo = gap.len();
                }
            }
            if at_end && closes_with_cut && Some(i) == last_text {
                hi = lo + clean.text[lo..].trim_end().len();
            }
            // The parser only removes text and rewrites whitespace at a cut, and it traces where
            // each byte it kept came from: a token is part of this content when any of its bytes
            // made it in. A space the parser wrote itself belongs to no token.
            let kept: Vec<usize> = clean
                .origin
                .get(lo..hi)
                .unwrap_or_default()
                .iter()
                .flatten()
                .map(|&o| at + o)
                .collect();
            if !kept.is_empty() {
                emit_logprobs(
                    logprobs,
                    // `kept` ascends: the parser keeps bytes in their order.
                    |s| {
                        kept.get(kept.partition_point(|&o| o < s.start))
                            .is_some_and(|&o| o < s.end)
                    },
                    on_delta,
                );
            }
            &clean.text[lo..hi]
        };
        if !content.is_empty() {
            note_shown(shown_gap, content);
            on_delta(Delta::Content(content.to_owned()));
        }
        fired.extend(calls);
    }
    // The rest of the stretch is reasoning, markers or calls, none of which is content. A group
    // that runs on past the stretch's end stays for the content it may still reach.
    let end = base + held.len();
    logprobs.retain(|s| s.start < base || s.end > end);
    for call in fired {
        on_delta(Delta::ToolCall {
            name: call.name,
            arguments: serde_json::to_string(&call.arguments)
                .expect("serde_json::Value always serializes"),
        });
    }
}

/// Whether removing calls from `text` (leaving `clean`) cut at its very start and at its very end:
/// all that precedes the first difference, or follows the last, is whitespace.
fn cut_edges(text: &str, clean: &str) -> (bool, bool) {
    let head = text
        .char_indices()
        .zip(clean.chars())
        .find(|((_, a), b)| a != b)
        .map_or(clean.len().min(text.len()), |((i, _), _)| i);
    let tail = text
        .char_indices()
        .rev()
        .zip(clean.chars().rev())
        .find(|((_, a), b)| a != b)
        .map_or(text.len() - clean.len().min(text.len()), |((i, a), _)| {
            i + a.len_utf8()
        });
    (
        text[..head].trim().is_empty(),
        text[tail..].trim().is_empty(),
    )
}

/// Record that `text` was emitted as content: the whitespace the shown content now ends in.
fn note_shown(gap: &mut Option<String>, text: &str) {
    if text.is_empty() {
        return;
    }
    let word = text.trim_end();
    if word.is_empty() {
        gap.get_or_insert_with(String::new).push_str(text);
    } else {
        *gap = Some(text[word.len()..].to_owned());
    }
}

/// One stretch of a held span: text, with its offset in the span, or the inside of a
/// `<think>…</think>`.
enum Span<'a> {
    Text(usize, &'a str),
    Reasoning(&'a str),
}

/// `text` split at its `<think>…</think>` spans (an unclosed one runs to the end), in order. A
/// `<think>` inside a tool-call block that closes, or inside the leading JSON object, is argument
/// text and opens nothing; a block or object with no closer is split from its opener on, as
/// [`ThinkGate`] does on the final flush (an object that never closes gates nothing, blocks in it
/// included). With `thinking` off only a `<think>` the text opens with is one, and nothing after
/// its `</think>` is ([`ThinkGate`] follows the same rule).
fn reasoning_spans(text: &str, thinking: bool) -> Vec<Span<'_>> {
    const TO: &str = think_gate::THINK_OPEN;
    const TC: &str = "</think>";
    let mut out = Vec::new();
    let mut at = 0;
    loop {
        // Each stretch of text, the head of the text or what follows a `</think>`, is read as a
        // reply of its own: a bare-JSON call is the whole of one, so a leading object gates it.
        let opener = if !thinking {
            // Only the text's own leading `<think>`; nothing after its `</think>` opens.
            match leading_think(text) {
                LeadingThink::At(o) if at == 0 => Some(o),
                _ => None,
            }
        } else {
            match leading_object(&text[at..]) {
                Leading::Closed(end) => think_outside_calls(text, at + end),
                Leading::Unclosed(open) => {
                    text[at + open + 1..].find(TO).map(|o| at + open + 1 + o)
                }
                Leading::No => think_outside_calls(text, at),
            }
        };
        let Some(o) = opener else { break };
        out.push(Span::Text(at, &text[at..o]));
        let inner = o + TO.len();
        let Some(c) = text[inner..].find(TC) else {
            out.push(Span::Reasoning(&text[inner..]));
            return out;
        };
        out.push(Span::Reasoning(&text[inner..inner + c]));
        at = inner + c + TC.len();
    }
    out.push(Span::Text(at, &text[at..]));
    out
}

/// What `text` opens with, after whitespace: a JSON object that closes (ending here), one that
/// never does (opening here), or something else.
enum Leading {
    No,
    Closed(usize),
    Unclosed(usize),
}

fn leading_object(text: &str) -> Leading {
    let lo = text.len() - text.trim_start_matches(LEADING_WS).len();
    if !text[lo..].starts_with('{') {
        return Leading::No;
    }
    let mut scan = ObjectScan::opened();
    text.bytes()
        .enumerate()
        .skip(lo + 1)
        .find_map(|(i, b)| scan.feed(b).then_some(i + 1))
        .map_or(Leading::Unclosed(lo), Leading::Closed)
}

/// The first `<think>` in `text[from..]` that no tool-call block that closes contains.
fn think_outside_calls(text: &str, mut from: usize) -> Option<usize> {
    use crate::tools::{pipe_block_end, HERMES_CLOSE, HERMES_OPEN, TC_CLOSE, TC_OPEN};
    const TO: &str = think_gate::THINK_OPEN;
    loop {
        let rest = &text[from..];
        let think = from + rest.find(TO)?;
        let hermes = rest.find(HERMES_OPEN).map(|at| (from + at, false));
        let pipe = rest.find(TC_OPEN).map(|at| (from + at, true));
        let opener = [hermes, pipe].into_iter().flatten().min();
        let Some((at, is_pipe)) = opener.filter(|&(at, _)| at < think) else {
            return Some(think);
        };
        let (body, end) = if is_pipe {
            let body = at + TC_OPEN.len();
            (body, pipe_block_end(text, body).map(|c| c + TC_CLOSE.len()))
        } else {
            let body = at + HERMES_OPEN.len();
            let end = text[body..]
                .find(HERMES_CLOSE)
                .map(|c| body + c + HERMES_CLOSE.len());
            (body, end)
        };
        match end {
            // The block closes: its text, `<think>` included, is the call's.
            Some(end) => from = end,
            // No closer: judged from its opener on.
            None => return text[body..].find(TO).map(|t| body + t),
        }
    }
}

/// The heads that put a reply in the channel format (E2B/gpt-oss): reasoning after the thought
/// marker, the answer after `<channel|>`.
const CHANNEL_THOUGHT: [&str; 2] = ["<|channel|>thought", "<|channel>thought"];

/// The length of the channel-format head `raw` starts with, or `None` for any other reply. THE test
/// for "this reply is in the channel format": streaming and [`ChatStream::finish`] both use it, so
/// they cannot disagree about where the content — and so a tool call — can be.
fn channel_thought_head(raw: &str) -> Option<usize> {
    CHANNEL_THOUGHT
        .iter()
        .find_map(|m| raw.starts_with(m).then_some(m.len()))
}

/// Emit, in order, the entries of every token group `in_content` picks — those whose text the
/// content delta about to go out carries — and forget them. Called just before that delta.
fn emit_logprobs(
    logprobs: &mut Vec<TokenSpan>,
    in_content: impl Fn(&TokenSpan) -> bool,
    on_delta: &mut dyn FnMut(Delta),
) {
    logprobs.retain_mut(|s| {
        if in_content(s) {
            for lp in s.lps.drain(..) {
                on_delta(Delta::Logprob(lp));
            }
            false
        } else {
            true
        }
    });
}

/// Emit the not-yet-sent slice of `raw[region_start .. region_end]` (past `*sent` bytes), holding back
/// a marker-length tail when `hold` (so a partial marker isn't emitted mid-stream), clamped to a UTF-8
/// boundary. Advances `*sent`.
#[allow(clippy::too_many_arguments)]
fn emit_region(
    raw: &str,
    region_start: usize,
    region_end: usize,
    hold: bool,
    sent: &mut usize,
    reasoning: bool,
    on_delta: &mut dyn FnMut(Delta),
    logprobs: &mut Vec<TokenSpan>,
) {
    const HOLD: usize = 12; // > the longest marker, so a partial one never streams
    let abs = region_start + *sent;
    if abs >= region_end {
        return;
    }
    let mut end = if hold {
        region_end.saturating_sub(HOLD).max(abs)
    } else {
        region_end
    };
    // Never split a token group across two content deltas: back the cut up to the start of the
    // group it falls in. When that is at or before where this delta starts, hold the text until
    // the next push. A cut at the region's own end is structural and stands. Reasoning carries no
    // entries, so it is cut anywhere.
    if !reasoning && !(!hold && end == region_end) {
        if let Some(s) = logprobs.iter().find(|s| s.start < end && s.end > end) {
            if s.start <= abs {
                return;
            }
            end = s.start;
        }
    }
    while end > abs && !raw.is_char_boundary(end) {
        end -= 1;
    }
    if end <= abs {
        return;
    }
    if reasoning {
        // A group wholly inside reasoning that has gone out can never be content: forget it now,
        // so a long reasoning span does not leave every content delta scanning its tokens.
        logprobs.retain(|s| s.start < region_start || s.end > end);
    } else {
        emit_logprobs(logprobs, |s| s.start < end && s.end > abs, on_delta);
    }
    let text = &raw[abs..end];
    if text.is_empty() {
        return;
    }
    on_delta(if reasoning {
        Delta::Reasoning(text.to_owned())
    } else {
        Delta::Content(text.to_owned())
    });
    *sent += text.len();
}

#[cfg(test)]
mod chat_stream_tests {
    use super::*;

    /// The tools the tests' replies call, declared when `on`.
    fn test_tools(on: bool) -> Option<crate::ToolSchemas> {
        on.then(|| {
            crate::ToolSchemas::from_tools(&serde_json::json!([
                {"type": "function", "function": {"name": "f"}},
                {"type": "function", "function": {"name": "x"}},
                {"type": "function", "function": {"name": "get_weather"}},
                {"type": "function", "function": {"name": "run_bash"}},
                {"type": "function", "function": {"name": "write_file"}},
            ]))
        })
    }

    /// Feed `pieces` through a `ChatStream` and collect every emitted delta (streaming + finish).
    fn run(pieces: &[&str], allow_tools: bool) -> (String, String, Vec<(String, String)>) {
        run_thinking(pieces, allow_tools, true)
    }

    /// [`run`] for a request with thinking `thinking`.
    fn run_thinking(
        pieces: &[&str],
        allow_tools: bool,
        thinking: bool,
    ) -> (String, String, Vec<(String, String)>) {
        let mut out: Vec<Delta> = Vec::new();
        let mut s = ChatStream::new(test_tools(allow_tools), thinking);
        {
            let mut od = |d: Delta| out.push(d);
            for p in pieces {
                s.push(p, &mut od);
            }
        }
        s.finish(&mut |d: Delta| out.push(d));
        let (mut r, mut c, mut t) = (String::new(), String::new(), Vec::new());
        for d in &out {
            match d {
                Delta::Reasoning(x) => r.push_str(x),
                Delta::Content(x) => c.push_str(x),
                Delta::ToolCall { name, arguments } => t.push((name.clone(), arguments.clone())),
                Delta::Logprob(_) => {}
            }
        }
        (r, c, t)
    }

    #[test]
    fn logprobs_ride_the_token_aligned_content_chunks() {
        fn lp(c: char) -> crate::TokenLogprob {
            crate::TokenLogprob {
                token: c as u32,
                text: c.to_string(),
                bytes: c.to_string().into_bytes(),
                logprob: -0.5,
                top: Vec::new(),
            }
        }
        let mut out: Vec<Delta> = Vec::new();
        let mut s = ChatStream::new(None, true);
        for c in "abcdefghijklmnop".chars() {
            s.push_with_logprobs(&c.to_string(), vec![lp(c)], &mut |d| out.push(d));
        }
        s.finish(&mut |d| out.push(d));

        let mut queued: Vec<String> = Vec::new();
        let mut content = String::new();
        for d in out {
            match d {
                Delta::Logprob(lp) => queued.push(lp.text),
                Delta::Content(text) => {
                    assert_eq!(
                        queued.len(),
                        text.chars().count(),
                        "chunk {text:?} has {queued:?}"
                    );
                    for (lp, c) in queued.drain(..).zip(text.chars()) {
                        assert_eq!(lp, c.to_string());
                    }
                    content.push_str(&text);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(content, "abcdefghijklmnop");
        assert!(queued.is_empty());
    }

    /// Feed `(piece, token id)` pairs, one token per piece, and pair every content delta with the
    /// entries emitted just ahead of it, as the server builds its chunks. An entry that is not
    /// followed by content, or is left over at the end, fails the test.
    fn content_chunks(pieces: &[(&str, u32)], allow_tools: bool) -> Vec<(String, Vec<u32>)> {
        let mut out: Vec<Delta> = Vec::new();
        let mut s = ChatStream::new(test_tools(allow_tools), true);
        for &(piece, id) in pieces {
            let lp = crate::TokenLogprob {
                token: id,
                text: piece.to_owned(),
                bytes: piece.as_bytes().to_vec(),
                logprob: -1.0,
                top: Vec::new(),
            };
            s.push_with_logprobs(piece, vec![lp], &mut |d| out.push(d));
        }
        s.finish(&mut |d| out.push(d));
        let mut chunks = Vec::new();
        let mut queued = Vec::new();
        for d in out {
            match d {
                Delta::Logprob(lp) => queued.push(lp.token),
                Delta::Content(text) => chunks.push((text, std::mem::take(&mut queued))),
                other => assert!(queued.is_empty(), "{queued:?} rode {other:?}"),
            }
        }
        assert!(queued.is_empty(), "{queued:?} were left with no content");
        chunks
    }

    /// `logprobs.content` describes `content`: the reasoning, and the `<think>` markers around
    /// it, are not the answer, so their tokens report nothing, and the answer's entries come in
    /// order on the chunks that carry their text.
    #[test]
    fn logprobs_cover_the_answer_and_not_the_reasoning() {
        let chunks = content_chunks(
            &[
                ("<think>", 1),
                ("\nhmm", 2),
                ("</think>", 3),
                ("\n\nYes", 4),
                (", it", 5),
                (" is.", 6),
            ],
            false,
        );
        let ids: Vec<u32> = chunks.iter().flat_map(|c| c.1.clone()).collect();
        assert_eq!(ids, [4, 5, 6]);
        let text: String = chunks.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(text, "\n\nYes, it is.");
        for (text, ids) in &chunks {
            assert!(!ids.is_empty(), "{text:?} has no entries");
        }
    }

    /// Prose between and after parsed calls is content, and carries its tokens' entries: the
    /// parser traces each byte it keeps back to the reply. The calls' tokens, and whitespace the
    /// cut dropped, report nothing.
    #[test]
    fn prose_around_parsed_calls_keeps_its_entries() {
        const CALL: &str = "{\"name\": \"f\", \"arguments\": {}}";
        let chunks = content_chunks(
            &[
                ("A", 1),
                ("<tool_call>", 2),
                (CALL, 3),
                ("</tool_call>", 4),
                (" then", 5),
                ("<tool_call>", 6),
                (CALL, 7),
                ("</tool_call>", 8),
                (" done.", 9),
            ],
            true,
        );
        assert_eq!(
            chunks,
            [
                ("A".to_owned(), vec![1]),
                (" then done.".to_owned(), vec![5, 9])
            ]
        );

        // A call that opens the reply: the line break after it is cut, so its token reports
        // nothing; the text after it does.
        let chunks = content_chunks(
            &[
                ("<tool_call>", 1),
                (CALL, 2),
                ("</tool_call>", 3),
                ("\n", 4),
                ("Done", 5),
                (".", 6),
            ],
            true,
        );
        assert_eq!(chunks, [("Done.".to_owned(), vec![5, 6])]);
    }

    /// A group that runs from a held stretch through a whole `<think>…</think>` into later
    /// content keeps its entry for that content, rather than being dropped with the stretch.
    #[test]
    fn a_group_past_a_settled_stretch_keeps_its_entry() {
        let chunks = content_chunks(
            &[
                ("Hi ", 1),
                ("<tool_call>", 2),
                ("{\"name\": \"f\", \"arguments\": {}}", 3),
                ("</tool_call><think>r</think>Done", 4),
            ],
            true,
        );
        assert_eq!(
            chunks,
            [("Hi ".to_owned(), vec![1]), ("Done".to_owned(), vec![4])]
        );
    }

    /// The entries of reasoning tokens are dropped as their reasoning goes out, so the queue
    /// holds only what is still pending however long the reasoning runs.
    #[test]
    fn reasoning_entries_do_not_pile_up() {
        let lp = |id: u32, text: &str| crate::TokenLogprob {
            token: id,
            text: text.to_owned(),
            bytes: text.as_bytes().to_vec(),
            logprob: -1.0,
            top: Vec::new(),
        };
        let mut s = ChatStream::new(None, true);
        let mut out = Vec::new();
        s.push_with_logprobs("<think>", vec![lp(0, "<think>")], &mut |d| out.push(d));
        let mut most = 0;
        for i in 1..=2000 {
            s.push_with_logprobs("word ", vec![lp(i, "word ")], &mut |d| out.push(d));
            most = most.max(s.queued_logprobs());
        }
        // The opener's group, and the few the reasoning's held-back tail still covers.
        assert!(most <= 5, "the queue reached {most}");
        s.push_with_logprobs("</think>", vec![lp(9000, "</think>")], &mut |d| out.push(d));
        s.push_with_logprobs("Answer", vec![lp(9001, "Answer")], &mut |d| out.push(d));
        s.finish(&mut |d| out.push(d));
        let ids: Vec<u32> = out
            .iter()
            .filter_map(|d| match d {
                Delta::Logprob(lp) => Some(lp.token),
                _ => None,
            })
            .collect();
        assert_eq!(ids, [9001]);
    }

    /// A `</think>` with no opener before it, after content has streamed: no panic, and the
    /// closer is text.
    #[test]
    fn a_stray_closer_after_streamed_content_does_not_panic() {
        let (r, c, _) = run(&["abcdefghijklmnopqrstuvwxyz", "</think>"], false);
        assert_eq!(r, "");
        assert_eq!(c, "abcdefghijklmnopqrstuvwxyz</think>");
    }

    /// The same reply pushed whole, a character at a time, and in uneven pieces gives the same
    /// reasoning, content and calls, with and without logprob entries — stray closers included.
    #[test]
    fn output_does_not_depend_on_chunking() {
        let replies = [
            "abcdefghijklmnopqrstuvwxyz</think>",
            "abc</think>def",
            "x</think>y<think>r</think>z",
            "</think></think>a",
            "<think>r</think>a</think>b",
            "lead</think> <think>think</think>\n\nanswer",
            "Hi <tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call></think>done",
            "<think>why</think>\n\n{\"name\": \"f\", \"arguments\": {}}",
            THINK_IN_HERMES_ARGS,
            THINK_IN_PIPE_ARGS,
            THINK_IN_BARE_ARGS,
            "<think>plan</think><tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"<think>x</think>\"}}</tool_call>",
            "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"<think>x\"}}",
            "<|tool_call>call:f{a:<|\"|>b<tool_call|><think>y</think>",
        ];
        fn feed(pieces: &[&str], tools: bool, entries: bool) -> (String, String, String) {
            let mut out = Vec::new();
            let mut s = ChatStream::new(test_tools(tools), true);
            for (i, p) in pieces.iter().enumerate() {
                let lps = if entries {
                    vec![crate::TokenLogprob {
                        token: i as u32,
                        text: p.to_string(),
                        bytes: p.as_bytes().to_vec(),
                        logprob: -1.0,
                        top: Vec::new(),
                    }]
                } else {
                    Vec::new()
                };
                s.push_with_logprobs(p, lps, &mut |d| out.push(d));
            }
            s.finish(&mut |d| out.push(d));
            let (mut r, mut c, mut t) = (String::new(), String::new(), String::new());
            for d in out {
                match d {
                    Delta::Reasoning(x) => r.push_str(&x),
                    Delta::Content(x) => c.push_str(&x),
                    Delta::ToolCall { name, arguments } => {
                        t.push_str(&format!("{name}{arguments};"))
                    }
                    Delta::Logprob(_) => {}
                }
            }
            (r, c, t)
        }
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for reply in replies {
            let chars: Vec<(usize, char)> = reply.char_indices().collect();
            let bytewise: Vec<&str> = chars
                .iter()
                .map(|&(i, ch)| &reply[i..i + ch.len_utf8()])
                .collect();
            let mut uneven = Vec::new();
            let mut at = 0;
            while at < reply.len() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let mut end = (at + 1 + (state % 7) as usize).min(reply.len());
                while !reply.is_char_boundary(end) {
                    end += 1;
                }
                uneven.push(&reply[at..end]);
                at = end;
            }
            for tools in [false, true] {
                for entries in [false, true] {
                    let whole = feed(&[reply], tools, entries);
                    assert_eq!(
                        feed(&bytewise, tools, entries),
                        whole,
                        "{reply:?} char by char, tools {tools}, entries {entries}"
                    );
                    assert_eq!(
                        feed(&uneven, tools, entries),
                        whole,
                        "{reply:?} in {uneven:?}, tools {tools}, entries {entries}"
                    );
                }
            }
        }
    }

    const THINK_IN_HERMES_ARGS: &str = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<think>x</think>\"}}</tool_call>";
    const THINK_IN_XML_ARGS: &str = "<tool_call>\n<function=write_file>\n<parameter=content>\n<think>x</think>\n</parameter>\n</function>\n</tool_call>";
    const THINK_IN_PIPE_ARGS: &str =
        "<|tool_call>call:write_file{content:<|\"|><think>x</think><|\"|>}<tool_call|>";
    const THINK_IN_BARE_ARGS: &str =
        "{\"name\":\"write_file\",\"arguments\":{\"content\":\"<think>x</think>\"}}";

    /// `reply` whole, a character at a time and cut in two at every character boundary: every way
    /// the stream can be fed that matters to a marker.
    fn every_split(reply: &str) -> Vec<Vec<&str>> {
        let mut all = vec![vec![reply]];
        all.push(
            reply
                .char_indices()
                .map(|(i, c)| &reply[i..i + c.len_utf8()])
                .collect(),
        );
        for at in reply.char_indices().map(|(i, _)| i).skip(1) {
            all.push(vec![&reply[..at], &reply[at..]]);
        }
        all
    }

    /// A `<think>` inside a tool call's arguments (a file being written that mentions the tag) is
    /// argument text: the call fires with it intact and nothing becomes reasoning or content, in
    /// every dialect and however the reply is cut. Real reasoning before or after the call still
    /// is reasoning.
    #[test]
    fn a_think_inside_tool_call_arguments_stays_in_the_call() {
        for (call, content) in [
            (THINK_IN_HERMES_ARGS, "<think>x</think>"),
            (THINK_IN_XML_ARGS, "<think>x</think>"),
            (THINK_IN_PIPE_ARGS, "<think>x</think>"),
            (THINK_IN_BARE_ARGS, "<think>x</think>"),
        ] {
            for (head, tail, reasoning) in [
                ("", "", ""),
                ("<think>plan</think>", "", "plan"),
                ("", "<think>after</think>", "after"),
            ] {
                let reply = format!("{head}{call}{tail}");
                for pieces in every_split(&reply) {
                    let (r, c, t) = run(&pieces, true);
                    assert_eq!(r, reasoning, "{pieces:?}");
                    assert_eq!(c, "", "{pieces:?}");
                    assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
                    assert_eq!(t[0].0, "write_file", "{pieces:?}");
                    let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
                    assert_eq!(args["content"].as_str().map(str::trim), Some(content));
                }
            }
        }
    }

    /// A pipe call whose string holds a closing marker and then a `<think>`: the call ends at the
    /// closer outside the string, so the tag stays in its arguments.
    #[test]
    fn a_pipe_string_holding_a_closer_and_a_think_stays_in_the_call() {
        let reply = "<|tool_call>call:write_file{content:<|\"|><tool_call|><think>x</think><|\"|>}<tool_call|>";
        for pieces in every_split(reply) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!((r.as_str(), c.as_str()), ("", ""), "{pieces:?}");
            assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
            let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
            assert_eq!(args["content"], "<tool_call|><think>x</think>");
        }
    }

    /// The accepted cost of waiting for a closer: a call cut off before it (by `max_tokens`) is no
    /// call, and the `<think>` in its arguments is judged as an unclosed block always was, on the
    /// final flush: it opens reasoning. A pipe block whose string never closes ends at its first
    /// plain closer, so a `<think>` after that one is reasoning too, and one before is not.
    /// So is the first object of a reply that never closes.
    #[test]
    fn a_think_in_a_call_cut_off_before_its_closer_is_reasoning() {
        let cut = THINK_IN_HERMES_ARGS.trim_end_matches("</tool_call>");
        let unclosed = "<|tool_call>call:f{a:<|\"|>b<tool_call|><think>y</think>";
        for (reply, r, c) in [
            (
                cut,
                "x",
                "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"\"}}",
            ),
            (unclosed, "y", "<|tool_call>call:f{a:<|\"|>b<tool_call|>"),
            // A leading object that never closes gates nothing either.
            ("{\"a\": <think>plan</think> b", "plan", "{\"a\":  b"),
        ] {
            for pieces in every_split(reply) {
                let (got_r, got_c, t) = run(&pieces, true);
                assert!(t.is_empty(), "{pieces:?}: {t:?}");
                assert_eq!((got_r.as_str(), got_c.as_str()), (r, c), "{pieces:?}");
            }
        }
    }

    /// With no tools offered no call is parsed, so a `<think>` in what looks like one is read as
    /// ever: reasoning.
    #[test]
    fn a_think_in_arguments_is_reasoning_when_no_tools_are_offered() {
        let (r, c, t) = run(&[THINK_IN_HERMES_ARGS], false);
        assert_eq!(r, "x");
        assert!(t.is_empty());
        assert!(c.starts_with("<tool_call>"), "{c:?}");
    }

    /// Held stretches split on the same rule as the stream: a `<think>` in a closed block or in
    /// the leading object is text, one in a block with no closer opens reasoning.
    #[test]
    fn reasoning_spans_skip_think_inside_tool_blocks() {
        fn spans(text: &str) -> Vec<(bool, String)> {
            reasoning_spans(text, true)
                .into_iter()
                .map(|s| match s {
                    Span::Text(_, t) => (false, t.to_owned()),
                    Span::Reasoning(r) => (true, r.to_owned()),
                })
                .collect()
        }
        let text = |t: &str| (false, t.to_owned());
        let reasoning = |r: &str| (true, r.to_owned());
        for call in [
            THINK_IN_HERMES_ARGS,
            THINK_IN_XML_ARGS,
            THINK_IN_PIPE_ARGS,
            THINK_IN_BARE_ARGS,
        ] {
            assert_eq!(spans(call), [text(call)], "{call:?}");
            let after = format!("{call} ok <think>r</think> done");
            assert_eq!(
                spans(&after),
                [text(&format!("{call} ok ")), reasoning("r"), text(" done")],
            );
        }
        // No closer: split from the opener on, as today.
        assert_eq!(
            spans("<tool_call>a<think>r</think>b"),
            [text("<tool_call>a"), reasoning("r"), text("b")]
        );
        // A string-aware pipe block, and the unclosed-delimiter fallback.
        let d = "<|\"|>";
        let held = format!("<|tool_call>call:f{{a:{d}<tool_call|>{d}}}<tool_call|>");
        assert_eq!(spans(&held), [text(&held)]);
        let broken = format!("<|tool_call>call:f{{a:{d}b<tool_call|><think>r</think>");
        assert_eq!(
            spans(&broken),
            [
                text(&format!("<|tool_call>call:f{{a:{d}b<tool_call|>")),
                reasoning("r"),
                text("")
            ]
        );
        // A leading object that never closes yields as it does without a gate: its first
        // `<think>` opens reasoning, even inside a block that closes.
        assert_eq!(
            spans("{\"a\":\"<tool_call>q<think>1</think></tool_call>"),
            [
                text("{\"a\":\"<tool_call>q"),
                reasoning("1"),
                text("</tool_call>")
            ]
        );
    }

    /// The fragments the generated replies are made of: object and string syntax, both tool
    /// dialects' openers and closers, the string delimiter, the reasoning tags, whitespace and text.
    const FRAGMENTS: [&str; 13] = [
        "{",
        "}",
        "\"",
        "<tool_call>",
        "</tool_call>",
        "<|tool_call>",
        "<tool_call|>",
        "<|\"|>",
        "<think>",
        "</think>",
        "x",
        " ",
        "\n",
    ];

    /// Call `f` with every sequence of `len` fragments, as its pieces and its text.
    fn for_each_reply(len: usize, mut f: impl FnMut(&[&'static str], &str)) -> usize {
        let mut idx = vec![0usize; len];
        let mut count = 0;
        loop {
            let pieces: Vec<&str> = idx.iter().map(|&i| FRAGMENTS[i]).collect();
            f(&pieces, &pieces.concat());
            count += 1;
            let mut k = 0;
            loop {
                if k == len {
                    return count;
                }
                idx[k] += 1;
                if idx[k] < FRAGMENTS.len() {
                    break;
                }
                idx[k] = 0;
                k += 1;
            }
        }
    }

    /// Where each reasoning span of `reply` opens, by `reasoning_spans`.
    fn span_openers(reply: &str, thinking: bool) -> Vec<usize> {
        let mut out = Vec::new();
        let mut spans = reasoning_spans(reply, thinking).into_iter().peekable();
        while let Some(span) = spans.next() {
            if let (Span::Text(at, t), Some(Span::Reasoning(_))) = (span, spans.peek()) {
                out.push(at + t.len());
            }
        }
        out
    }

    /// The stream's opener (`ThinkGate`, fed a push at a time) and a stretch's (`reasoning_spans`)
    /// are one rule: on every generated reply they pick the same `<think>`, however the reply is
    /// cut, and so does each later one, found as the stream goes on, by a gate started after the
    /// last `</think>`. With no tools the gate is a plain search.
    #[test]
    fn the_gate_and_reasoning_spans_pick_the_same_think() {
        let tools = test_tools(true);
        let count = for_each_reply(5, |pieces, reply| {
            let streamed = {
                let mut gate = ThinkGate::new(true);
                let mut raw = String::new();
                for p in pieces {
                    raw.push_str(p);
                    gate.open(&raw, tools.as_ref(), false);
                }
                gate.open(&raw, tools.as_ref(), true)
            };
            let mut gates = Vec::new();
            let mut at = 0;
            while let Some(o) = ThinkGate::new(true).open(&reply[at..], tools.as_ref(), true) {
                gates.push(at + o);
                match reply[at + o..].find("</think>") {
                    Some(c) => at += o + c + "</think>".len(),
                    None => break,
                }
            }
            assert_eq!(streamed, gates.first().copied(), "{pieces:?}: streamed");
            assert_eq!(
                gates,
                span_openers(reply, true),
                "{pieces:?}: gate against spans"
            );
            assert_eq!(
                ThinkGate::new(true).open(reply, None, true),
                reply.find("<think>"),
                "{pieces:?}: no tools"
            );
            // Thinking off: only a reply's leading `<think>` opens, with or without tools, found
            // a push at a time or in the whole, and a stretch's spans agree.
            let rest = reply.trim_start_matches([' ', '\n', '\t', '\r']);
            let leading = rest
                .starts_with("<think>")
                .then(|| reply.len() - rest.len());
            for tools in [tools.as_ref(), None] {
                let mut gate = ThinkGate::new(false);
                let mut raw = String::new();
                for p in pieces {
                    raw.push_str(p);
                    gate.open(&raw, tools, false);
                }
                assert_eq!(gate.open(&raw, tools, true), leading, "{pieces:?}: off");
                assert_eq!(
                    ThinkGate::new(false).open(reply, tools, true),
                    leading,
                    "{pieces:?}: off, whole"
                );
            }
            assert_eq!(
                span_openers(reply, false),
                leading.into_iter().collect::<Vec<_>>(),
                "{pieces:?}: off, spans"
            );
        });
        assert_eq!(count, FRAGMENTS.len().pow(5));
    }

    /// Through `ChatStream` itself, on a sample of the generated replies: the whole reply and the
    /// reply a character at a time give the same reasoning, content and calls, with and without
    /// tools; with no tools the reasoning is the first `<think>` block; with tools it is what
    /// `reasoning_spans` finds in the whole reply. That model holds where the stream and the spans
    /// look at the same text: the stream reads only the first `<think>` of a reply's plain
    /// content as a reasoning opener (a later one is content, outside a held stretch), so replies
    /// with several are left to the opener test above (B-CHAT-SECOND-THINK-IN-HELD-STRETCH).
    #[test]
    fn chat_stream_agrees_with_reasoning_spans_on_generated_replies() {
        let (mut checked, mut with_reasoning) = (0usize, 0usize);
        let mut n = 0usize;
        for_each_reply(5, |_, reply| {
            n += 1;
            if !n.is_multiple_of(11) {
                return;
            }
            let chars: Vec<&str> = reply
                .char_indices()
                .map(|(i, c)| &reply[i..i + c.len_utf8()])
                .collect();
            for tools in [false, true] {
                let whole = run(&[reply], tools);
                assert_eq!(whole, run(&chars, tools), "{reply:?}, tools {tools}");
            }
            // Thinking off: chunking changes nothing; the reasoning is the reply's leading
            // `<think>` block, and what `reasoning_spans` finds in it, with or without tools.
            for tools in [false, true] {
                let whole = run_thinking(&[reply], tools, false);
                assert_eq!(
                    whole,
                    run_thinking(&chars, tools, false),
                    "{reply:?}, tools {tools}, thinking off"
                );
                let want: String = reasoning_spans(reply, false)
                    .into_iter()
                    .filter_map(|s| match s {
                        Span::Reasoning(r) => Some(r),
                        Span::Text(..) => None,
                    })
                    .collect();
                assert_eq!(whole.0, want, "{reply:?}, tools {tools}, thinking off");
            }
            let (got, _, _) = run(&[reply], false);
            let want = reply.find("<think>").map_or("", |o| {
                let rest = &reply[o + "<think>".len()..];
                &rest[..rest.find("</think>").unwrap_or(rest.len())]
            });
            assert_eq!(got, want, "{reply:?}, no tools");
            if reply.matches("<think>").count() <= 1 {
                let (got, _, _) = run(&[reply], true);
                let want: String = reasoning_spans(reply, true)
                    .into_iter()
                    .filter_map(|s| match s {
                        Span::Reasoning(r) => Some(r),
                        Span::Text(..) => None,
                    })
                    .collect();
                assert_eq!(got, want, "{reply:?}, tools");
                checked += 1;
                with_reasoning += usize::from(!want.is_empty());
            }
        });
        assert!(checked > 20_000, "{checked}");
        assert!(with_reasoning > 1_000, "{with_reasoning}");
    }

    /// A held stretch that turns out to hold no call goes out verbatim with its tokens' entries;
    /// a parsed call's tokens are not content and report nothing.
    #[test]
    fn logprobs_follow_settled_text_and_skip_parsed_calls() {
        let chunks = content_chunks(&[("Hi ", 1), ("<tool_call>", 2), ("oops", 3)], true);
        let ids: Vec<u32> = chunks.iter().flat_map(|c| c.1.clone()).collect();
        assert_eq!(ids, [1, 2, 3]);
        let text: String = chunks.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(text, "Hi <tool_call>oops");

        let chunks = content_chunks(
            &[
                ("Sure", 1),
                ("<tool_call>", 2),
                ("{\"name\": \"f\", \"arguments\": {}}", 3),
                ("</tool_call>", 4),
            ],
            true,
        );
        assert_eq!(chunks, [("Sure".to_owned(), vec![1])]);
    }

    #[test]
    fn streams_channel_thought_then_final() {
        // E2B/gpt-oss channel format: reasoning after the thought marker, content after the
        // final-answer marker — streamed as Reasoning/Content like the <think> form.
        let (r, c, t) = run(
            &[
                "<|channel>th",
                "ought\nreaso",
                "ning<chan",
                "nel|>the answer",
            ],
            false,
        );
        assert_eq!(r.trim(), "reasoning");
        assert_eq!(c.trim(), "the answer");
        assert!(t.is_empty());
    }

    #[test]
    fn prefilled_think_via_injected_opener() {
        // Template-prefilled thinking (Qwen3.5): the caller injects "<think>" before the model's
        // mid-reasoning output; the splitter then treats the head as Reasoning.
        let (r, c, t) = run(&["<think>", "reasoning here", "</think>", "answer"], false);
        assert_eq!(r.trim(), "reasoning here");
        assert_eq!(c.trim(), "answer");
        assert!(t.is_empty());
    }

    #[test]
    fn streams_think_then_content() {
        let (r, c, t) = run(
            &["<think>", "reason", "ing", "</think>", "the ", "answer"],
            true,
        );
        assert_eq!(r.trim(), "reasoning");
        assert_eq!(c.trim(), "the answer");
        assert!(t.is_empty());
    }

    #[test]
    fn plain_content_no_think() {
        let (r, c, _) = run(&["hello ", "world, this is a longer reply"], true);
        assert!(r.trim().is_empty());
        assert_eq!(c.trim(), "hello world, this is a longer reply");
    }

    #[test]
    fn tool_call_buffered_and_parsed() {
        let (r, _c, t) = run(
            &[
                "<think>plan</think>",
                "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
            ],
            true,
        );
        assert_eq!(r.trim(), "plan");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].0, "run_bash");
        assert!(t[0].1.contains("ls"));
    }

    #[test]
    fn tool_choice_none_keeps_tool_text_as_content() {
        // allow_tools=false → a <tool_call> block is NOT extracted; it stays content.
        let (_r, c, t) = run(&["<tool_call>{\"name\":\"x\"}</tool_call>"], false);
        assert!(t.is_empty());
        assert!(c.contains("tool_call"));
    }

    #[test]
    fn pipe_form_tool_call_not_streamed_as_content() {
        // gemma4/E2B/DG pipe form has no `<tool_call>` substring — it must still gate content
        // and fire exactly once as a ToolCall (not leak as Content AND duplicate).
        let (_r, c, t) = run(
            &[
                "<|tool_",
                "call>call:get_weather{city:<|\"|>Par",
                "is<|\"|>}",
                "<tool_call|>",
            ],
            true,
        );
        assert!(
            !c.contains("tool_call") && !c.contains("get_weather"),
            "pipe markup leaked as content: {c:?}"
        );
        assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
        assert_eq!(t[0].0, "get_weather");
    }

    #[test]
    fn bare_json_tool_call_not_streamed_as_content() {
        // Llama-3 bare-JSON form: the whole body is one JSON object — no markers at all.
        let (_r, c, t) = run(
            &[
                "{\"name\": \"get_weather\", ",
                "\"parameters\": {\"city\": \"Paris\"}}",
            ],
            true,
        );
        assert!(c.trim().is_empty(), "bare json leaked as content: {c:?}");
        assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
        assert_eq!(t[0].0, "get_weather");
    }

    /// A JSON answer with a `name` field is an answer, not a call to a tool of that name: it
    /// streams as content, whole and one character at a time, while a call to a declared tool
    /// still fires.
    #[test]
    fn a_json_answer_with_a_name_field_streams_as_content() {
        let answer = "{\"name\": \"Alice\", \"age\": 30}";
        let chars: Vec<String> = answer.chars().map(String::from).collect();
        let by_char: Vec<&str> = chars.iter().map(String::as_str).collect();
        for pieces in [vec![answer], by_char] {
            let (r, c, t) = run(&pieces, true);
            assert!(t.is_empty(), "a JSON answer became a call: {t:?}");
            assert_eq!((r.as_str(), c.as_str()), ("", answer));
        }
        let (_, c, t) = run(&["{\"name\": \"get_weather\", \"parameters\": {}}"], true);
        assert_eq!((c.as_str(), t.len()), ("", 1));
    }

    #[test]
    fn content_with_stray_brace_not_swallowed() {
        // Ordinary prose that merely contains a brace mid-text must NOT be treated as a call.
        let (_r, c, t) = run(
            &[
                "The config is {",
                "\"a\": 1} and that is the whole story here, nothing more.",
            ],
            true,
        );
        assert!(t.is_empty(), "stray brace misparsed as tool call: {t:?}");
        assert!(c.contains("The config is"), "content lost: {c:?}");
        assert!(c.contains("whole story"), "content truncated: {c:?}");
    }

    /// A `<tool_call>` mentioned inside the reasoning must not hide the real call that follows in
    /// the content: the real one is buffered (not streamed as raw markup) and fires exactly once.
    #[test]
    fn tool_marker_in_reasoning_does_not_hide_the_real_call() {
        let call = "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>";
        for pipe in [false, true] {
            let (mention, real) = if pipe {
                (
                    "I could emit <|tool_call> here",
                    "<|tool_call>call:run_bash{command:<|\"|>ls<|\"|>}<tool_call|>",
                )
            } else {
                ("I could emit <tool_call> here", call)
            };
            let pieces = ["<think>", mention, "</think>", "Sure. ", real];
            let (_r, c, t) = run(&pieces, true);
            assert!(
                !c.contains("run_bash"),
                "the call streamed as content: {c:?}"
            );
            assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
            assert_eq!(t[0].0, "run_bash");
        }
    }

    /// A call quoted inside a channel-format thought block is reasoning, not a call: the stream
    /// never treats it as one, and `finish` must not either.
    #[test]
    fn tool_call_in_channel_reasoning_is_not_a_call() {
        let (r, c, t) = run(
            &[
                "<|channel>thought\nmaybe <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}",
                "<tool_call|> but no<channel|>It is sunny.",
            ],
            true,
        );
        assert!(r.contains("maybe"), "reasoning lost: {r:?}");
        assert_eq!(c.trim(), "It is sunny.");
        assert!(t.is_empty(), "a call quoted in the reasoning fired: {t:?}");
    }

    /// A `<think>`-format reply whose content merely mentions a channel marker is still a
    /// `<think>`-format reply: the call streaming held back must fire at `finish`, not vanish into
    /// an empty channel-format body.
    #[test]
    fn a_quoted_channel_marker_does_not_switch_formats() {
        let (_r, c, t) = run(
            &[
                "<think>plan</think>",
                "The <|channel> marker is how E2B splits. ",
                "<tool_call>\n{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>",
            ],
            true,
        );
        assert!(c.contains("<|channel> marker"), "content lost: {c:?}");
        assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
        assert_eq!(t[0].0, "run_bash");
    }

    /// With tools on, a reply opening with a JSON object that is not a call streams once the
    /// object closes, instead of arriving as one chunk at `finish`. Braces and an escaped quote
    /// inside a string do not end the object early.
    #[test]
    fn a_leading_json_answer_streams_before_finish() {
        let pieces = [
            "{\"a\": [1, ",
            "2], \"b\": \"x} \\\"q\\\" {\"}",
            " and the prose after it keeps coming",
            " for a while longer.",
        ];
        let mut s = ChatStream::new(test_tools(true), true);
        let mut streamed = String::new();
        for p in pieces {
            s.push(p, &mut |d| {
                if let Delta::Content(x) = d {
                    streamed.push_str(&x)
                }
            });
        }
        assert!(
            streamed.starts_with("{\"a\": [1, 2], \"b\": \"x} \\\"q\\\" {\"}"),
            "the object was not streamed before finish: {streamed:?}"
        );
        let (_r, c, t) = run(&pieces, true);
        assert!(t.is_empty(), "a plain object fired as a call: {t:?}");
        assert_eq!(c, pieces.concat());
    }

    /// Content before a `<think>` that does not open the reply streams, in order, and does not
    /// shift the content after `</think>`.
    #[test]
    fn content_before_a_late_think_is_streamed() {
        let pieces = [
            "Sure, let me check. ",
            "<think>",
            "plan",
            "</think>",
            "It is 4.",
        ];
        let mut out = Vec::new();
        let mut s = ChatStream::new(None, true);
        for p in pieces {
            s.push(p, &mut |d| out.push(d));
        }
        s.finish(&mut |d| out.push(d));
        let lead = out
            .iter()
            .position(|d| matches!(d, Delta::Content(x) if x.contains("check.")));
        let think = out.iter().position(|d| matches!(d, Delta::Reasoning(_)));
        assert!(
            lead < think && lead.is_some(),
            "lead missing or late: {out:?}"
        );
        let (r, c, _) = run(&pieces, false);
        assert_eq!(r, "plan");
        assert_eq!(c, "Sure, let me check. It is 4.");
    }

    /// Every way to cut `reply` in two, plus the reply whole and a character at a time, run with
    /// thinking `thinking`: all must give the one result, which is returned.
    fn run_every_split(
        reply: &str,
        tools: bool,
        thinking: bool,
    ) -> (String, String, Vec<(String, String)>) {
        let whole = run_thinking(&[reply], tools, thinking);
        for at in reply.char_indices().map(|(i, _)| i) {
            let pieces = [&reply[..at], &reply[at..]];
            assert_eq!(
                whole,
                run_thinking(&pieces, tools, thinking),
                "{reply:?} at {at}"
            );
        }
        let chars: Vec<&str> = reply
            .char_indices()
            .map(|(i, c)| &reply[i..i + c.len_utf8()])
            .collect();
        assert_eq!(
            whole,
            run_thinking(&chars, tools, thinking),
            "{reply:?} by char"
        );
        whole
    }

    /// With thinking off the template closed the reasoning block, so a `<think>` that comes after
    /// content has started is prose: it and what follows stay content, whole, at every split,
    /// with and without tools.
    #[test]
    fn a_late_think_with_thinking_off_stays_content() {
        for reply in [
            "Wrap it in <think>plan</think> tags.",
            "Wrap it in <think> and the rest is yours",
            "Done.</think>",
            "{\"a\":1}<think>b</think>c",
        ] {
            for tools in [false, true] {
                let (r, c, t) = run_every_split(reply, tools, false);
                assert_eq!(
                    (r.as_str(), c.as_str()),
                    ("", reply),
                    "{reply:?}, tools {tools}"
                );
                assert!(t.is_empty(), "{reply:?}");
            }
        }
        // A call's lead-in and what follows the call: still no reasoning.
        let call = "Sure <tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call> <think>b</think>";
        let (r, c, t) = run_every_split(call, true, false);
        assert_eq!(r, "");
        assert_eq!(t.len(), 1);
        assert!(c.contains("<think>b</think>"), "{c:?}");
    }

    /// With thinking on the same replies keep their late reasoning, as before.
    #[test]
    fn a_late_think_with_thinking_on_is_reasoning() {
        for tools in [false, true] {
            let reply = "Wrap it in <think>plan</think> tags.";
            let (r, c, _) = run_every_split(reply, tools, true);
            assert_eq!((r.as_str(), c.as_str()), ("plan", "Wrap it in  tags."));
        }
    }

    /// A `<think>` the reply opens with is the reasoning either way, after whitespace too; the one
    /// after its `</think>` is content with thinking off.
    #[test]
    fn a_leading_think_opens_reasoning_with_thinking_off_too() {
        for tools in [false, true] {
            for (reply, content) in [
                ("<think>plan</think>It is 4.", "It is 4."),
                ("\n <think>plan</think>It is 4.", "\n It is 4."),
            ] {
                for thinking in [false, true] {
                    let (r, c, _) = run_every_split(reply, tools, thinking);
                    assert_eq!((r.as_str(), c.as_str()), ("plan", content), "{reply:?}");
                }
            }
            let reply = "<think>a</think>x<think>b</think>y";
            let (r, c, _) = run_every_split(reply, tools, false);
            assert_eq!((r.as_str(), c.as_str()), ("a", "x<think>b</think>y"));
        }
    }

    /// A lead-in held at a tool-call opener before a `<think>` (a leading `{`, a `<tool_call>`)
    /// that turns out not to be a call is emitted at `finish`, ahead of the content after the
    /// reasoning, instead of vanishing.
    #[test]
    fn a_held_lead_in_that_is_no_call_is_emitted_in_order() {
        for (pieces, want) in [
            (
                &[
                    "{not a call} so ",
                    "<think>",
                    "plan",
                    "</think>",
                    "an answer long enough to stream",
                ][..],
                "{not a call} so an answer long enough to stream",
            ),
            (
                &[
                    "Hi <tool_call>oops ",
                    "<think>",
                    "plan",
                    "</think>",
                    "done, and more after that",
                ][..],
                "Hi <tool_call>oops done, and more after that",
            ),
        ] {
            let (r, c, t) = run(pieces, true);
            assert_eq!(r, "plan");
            assert!(t.is_empty(), "no call was made: {t:?}");
            assert_eq!(c, want);
        }
    }

    /// A call after the reasoning is judged on the content after `</think>` alone, the region
    /// streaming held: the lead-in before `<think>` does not stop it from firing.
    #[test]
    fn a_call_after_reasoning_fires_despite_a_lead_in() {
        let (_r, c, t) = run(
            &[
                "Sure. ",
                "<think>",
                "plan",
                "</think>",
                "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}",
            ],
            true,
        );
        assert_eq!(t.len(), 1, "expected exactly one tool call, got {t:?}");
        assert_eq!(t[0].0, "get_weather");
        assert_eq!(c, "Sure. ");
    }

    /// A held tool-call marker whose body is not a call is shown as content, not dropped.
    #[test]
    fn a_marker_that_holds_no_call_is_emitted_as_content() {
        let (_r, c, t) = run(&["Here: ", "<tool_call>not json</tool_call>"], true);
        assert!(t.is_empty(), "{t:?}");
        assert_eq!(c, "Here: <tool_call>not json</tool_call>");
    }

    /// A `<think>` span after a call in the held stretch is reasoning: it must not reach the
    /// content.
    #[test]
    fn reasoning_after_a_held_call_is_not_content() {
        let (r, c, t) = run(
            &[
                "<think>plan</think>",
                "<tool_call>{\"name\": \"run_bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>",
                "<think>second thoughts</think>",
                "Done after the call.",
            ],
            true,
        );
        assert_eq!(t.len(), 1, "{t:?}");
        assert!(!c.contains("think") && !c.contains("second"), "{c:?}");
        assert!(c.contains("Done after the call."), "{c:?}");
        assert!(r.contains("second thoughts"), "{r:?}");
    }

    /// A `<tool_call>` block that does not parse is shown as content whether or not a valid
    /// call sits beside it.
    #[test]
    fn an_unparseable_block_beside_a_call_is_shown() {
        let (_r, c, t) = run(
            &[
                "Here: ",
                "<tool_call>not json</tool_call> and ",
                "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
            ],
            true,
        );
        assert_eq!(t.len(), 1, "{t:?}");
        assert!(c.contains("<tool_call>not json</tool_call>"), "{c:?}");
    }

    /// Prose after a removed call keeps the whitespace that separated it from the prose before.
    #[test]
    fn prose_around_a_removed_call_is_not_glued() {
        let (_r, c, t) = run(
            &[
                "Sure.",
                "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
                " More text after it.",
            ],
            true,
        );
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(c, "Sure. More text after it.");
    }

    /// Every delta, in emission order (streaming + finish).
    fn deltas(pieces: &[&str]) -> Vec<Delta> {
        let mut out = Vec::new();
        let mut s = ChatStream::new(test_tools(true), true);
        for p in pieces {
            s.push(p, &mut |d| out.push(d));
        }
        s.finish(&mut |d| out.push(d));
        out
    }

    fn first_at(out: &[Delta], pred: impl Fn(&Delta) -> bool) -> usize {
        out.iter()
            .position(pred)
            .unwrap_or_else(|| panic!("no such delta in {out:?}"))
    }

    /// A held stretch is settled in the order it was written: the content before a `<think>` in
    /// it, then that reasoning, then the content after it.
    #[test]
    fn a_held_stretch_settles_in_textual_order() {
        let out = deltas(&[
            "<think>plan</think>",
            "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call> Before.",
            "<think>second</think>",
            " After.",
        ]);
        let before = first_at(
            &out,
            |d| matches!(d, Delta::Content(x) if x.contains("Before")),
        );
        let mid = first_at(
            &out,
            |d| matches!(d, Delta::Reasoning(x) if x.contains("second")),
        );
        let after = first_at(
            &out,
            |d| matches!(d, Delta::Content(x) if x.contains("After")),
        );
        assert!(before < mid && mid < after, "{out:?}");
    }

    /// A lead-in held at an opener before `<think>` reaches the reader before the reasoning that
    /// follows it, not at `finish` after it.
    #[test]
    fn a_held_lead_in_arrives_before_the_reasoning_after_it() {
        let out = deltas(&["Hi <tool_call>oops ", "<think>", "plan", "</think>", "done"]);
        let lead = first_at(
            &out,
            |d| matches!(d, Delta::Content(x) if x.contains("oops")),
        );
        let think = first_at(&out, |d| matches!(d, Delta::Reasoning(_)));
        assert!(lead < think, "{out:?}");
    }

    /// Whitespace that only separated a removed call from its neighbours is not shown, and a gap
    /// that keeps two words apart is.
    #[test]
    fn whitespace_left_by_a_removed_call_is_dropped() {
        const CALL: &str = "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>";
        for (pieces, want) in [
            (vec![CALL, "\n\nI'll check."], "I'll check."),
            (vec!["A ", CALL, " B"], "A B"),
            (vec!["A ", CALL, " and ", CALL, " B"], "A and B"),
            (vec!["I'll check.\n", CALL, "\n"], "I'll check.\n"),
        ] {
            let (_r, c, t) = run(&pieces, true);
            assert!(!t.is_empty(), "{pieces:?}: no call fired");
            assert_eq!(c, want, "{pieces:?}");
        }
    }

    const GOOD_CALL: &str = "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>";

    /// A removed call's gap is judged against what the reader was actually shown — `"Hi "` here,
    /// not the held call markup that followed it in the raw text.
    #[test]
    fn a_cut_gap_is_judged_against_the_shown_text() {
        let lead = format!("Hi {GOOD_CALL}");
        let main = format!("{GOOD_CALL} Done.");
        let (_r, c, t) = run(&[&lead, "<think>p</think>", &main], true);
        assert_eq!(t.len(), 2, "{t:?}");
        assert_eq!(c, "Hi Done.");
    }

    /// Whitespace is trimmed only where a call was cut out: a span after a `</think>` keeps its
    /// leading line breaks, though a call later in it was removed.
    #[test]
    fn a_span_after_reasoning_keeps_its_line_breaks() {
        let first = format!("{GOOD_CALL}Before.\n");
        let last = format!("\n\nAfter {GOOD_CALL}");
        let (_r, c, _t) = run(
            &["<think>p</think>", &first, "<think>t</think>", &last],
            true,
        );
        assert_eq!(c, "Before.\n\n\nAfter");
    }

    /// A lead-in's last words keep the space before the content after the reasoning: only a
    /// call's own cut is trimmed, and the lead-in does not end the reply.
    #[test]
    fn a_lead_in_keeps_the_space_before_later_content() {
        let lead = format!("Hi {GOOD_CALL} now ");
        let (_r, c, _t) = run(&[&lead, "<think>p</think>", "Done."], true);
        assert_eq!(c, "Hi now Done.");
    }

    /// Only the stretch's LAST text span ends the reply: a span that closes with a call before
    /// reasoning keeps its trailing gap, so the text after the reasoning is not glued to it.
    #[test]
    fn only_the_last_span_of_a_stretch_loses_its_trailing_gap() {
        let held = format!("{GOOD_CALL}X {GOOD_CALL}<think>r</think>Y");
        let (r, c, t) = run(&["<think>p</think>", &held], true);
        assert_eq!(t.len(), 2, "{t:?}");
        assert_eq!(r, "pr");
        assert_eq!(c, "X Y");
    }

    /// With tools allowed and no call parsed, the content is the reply's text byte for byte,
    /// whitespace included.
    #[test]
    fn a_reply_with_no_parsed_call_is_byte_identical() {
        for pieces in [
            &["Here:  ", "<tool_call>not json</tool_call>", "\n\n  "][..],
            &["{not a call}  \n", "<think>p</think>", "  ok  "][..],
            &["Hi <tool_call>oops\n\n", "<think>p</think>", "\n done"][..],
        ] {
            let want: String = pieces
                .iter()
                .map(|p| {
                    p.split("<think>").next().unwrap_or_default().to_owned()
                        + p.split("</think>").nth(1).unwrap_or_default()
                })
                .collect();
            let (_r, c, t) = run(pieces, true);
            assert!(t.is_empty(), "{t:?}");
            assert_eq!(c, want, "{pieces:?}");
        }
    }

    /// A Hermes call followed by a pipe-format call: both fire and neither is shown.
    #[test]
    fn mixed_dialect_calls_all_fire() {
        let (_r, c, t) = run(
            &[
                "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
            ],
            true,
        );
        let names: Vec<&str> = t.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["run_bash", "get_weather"]);
        assert!(!c.contains("tool_call"), "{c:?}");
    }

    /// A pipe call whose strings hold `"`, a backslash sequence and the closing marker fires once
    /// with the raw text, split at every byte and fed char by char (the parser is llama.cpp's
    /// `gemma4-string` rule, see `tools::tests::gemma_string_cases`).
    #[test]
    fn a_gemma_string_survives_every_split() {
        let text = "Hi <|tool_call>call:bash{command:<|\"|>echo \"hi\" > C:\\new<tool_call|><|\"|>,e:<|\"|><|\"|>}<tool_call|>";
        let want = serde_json::json!({"command": "echo \"hi\" > C:\\new<tool_call|>", "e": ""});
        let check = |pieces: &[&str]| {
            let (_r, c, t) = run(pieces, true);
            assert_eq!(c.trim(), "Hi", "{pieces:?}");
            assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
            assert_eq!(t[0].0, "bash");
            let got: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
            assert_eq!(got, want, "{pieces:?}");
        };
        for at in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
            check(&[&text[..at], &text[at..]]);
        }
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        check(&pieces);
    }

    /// A `<|"|>` string beside a JSON-quoted one in the same call, at every split. This pins
    /// infr's own leniency: llama.cpp's `gemma4-value` has no JSON-quoted string and rejects it.
    #[test]
    fn a_gemma_string_beside_a_json_quoted_one_survives_every_split() {
        let text = "<|tool_call>call:w{a:<|\"|>x\"z<|\"|>,b:\"y\"}<tool_call|>";
        let want = serde_json::json!({"a": "x\"z", "b": "y"});
        let check = |pieces: &[&str]| {
            let (_r, c, t) = run(pieces, true);
            assert_eq!(c, "", "{pieces:?}");
            assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
            let got: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
            assert_eq!(got, want, "{pieces:?}");
        };
        for at in (0..text.len()).filter(|&i| text.is_char_boundary(i)) {
            check(&[&text[..at], &text[at..]]);
        }
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        check(&pieces);
    }

    /// Quoted channel markers in prose survive both before AND after a parsed tool call in a
    /// non-channel reply.
    #[test]
    fn quoted_channel_markers_survive_beside_a_parsed_call() {
        let (_r, c, t) = run(
            &[
                "<think>plan</think>",
                "Before <|channel> ",
                "<tool_call>{\"name\": \"run_bash\", \"arguments\": {}}</tool_call>",
                " and after <|channel> and <channel|>.",
            ],
            true,
        );
        assert_eq!(t.len(), 1, "{t:?}");
        assert_eq!(c, "Before <|channel> and after <|channel> and <channel|>.");
    }

    /// A closed leading JSON answer that quotes `<tool_call>`, `<|tool_call>`, and `<think>`
    /// streams as content with no spurious reasoning split, and a real call *after* the closed
    /// object still fires.
    #[test]
    fn a_leading_json_answer_quoting_tool_and_think_stays_content() {
        for reply in [
            r#"{"note":"<tool_call>","x":"<think>"}"#,
            r#"{"note":"<|tool_call>","x":"<think>"}"#,
            "{<tool_call><think>}{",
            "  {\"note\":\"<tool_call>\",\"x\":\"<think>\"}",
        ] {
            for pieces in every_split(reply) {
                let (r, c, t) = run(&pieces, true);
                assert_eq!((r.as_str(), c.as_str()), ("", reply), "{pieces:?}");
                assert!(t.is_empty(), "{pieces:?}: {t:?}");
            }
        }
        // A real tool call after the closed leading JSON object still fires.
        let reply =
            "{\"note\":\"<tool_call>\"}\n<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
        for pieces in every_split(reply) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!(r, "", "{pieces:?}");
            assert_eq!(c, "{\"note\":\"<tool_call>\"}\n", "{pieces:?}");
            assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
            assert_eq!(t[0].0, "f", "{pieces:?}");
        }
        // A bare-JSON tool call whose own argument string quotes `<tool_call>` still fires.
        let bare = r#"{"name":"write_file","arguments":{"content":"<tool_call>"}}"#;
        for pieces in every_split(bare) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!((r.as_str(), c.as_str()), ("", ""), "{pieces:?}");
            assert_eq!(t.len(), 1, "{pieces:?}: {t:?}");
            assert_eq!(t[0].0, "write_file", "{pieces:?}");
            let args: serde_json::Value = serde_json::from_str(&t[0].1).unwrap();
            assert_eq!(args["content"], "<tool_call>");
        }
    }

    /// An unclosed leading JSON object that quotes a tool opener does not start a held stretch
    /// mid-object: it stays content (with no spurious tool call or extra reasoning split).
    #[test]
    fn an_unclosed_leading_json_object_quoting_tool_opener_ignores_it() {
        // Complete `<tool_call>` inside an unclosed leading `{`: stays content, never fires.
        let unclosed_call = "{\"a\":\"<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>\"";
        for pieces in every_split(unclosed_call) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!((r.as_str(), c.as_str()), ("", unclosed_call), "{pieces:?}");
            assert!(t.is_empty(), "{pieces:?}: {t:?}");
        }
        // After a leading `<think>`, an unclosed leading `{` quoting `<tool_call>` and `<think>`
        // stays plain content (no spurious held-stretch reasoning split).
        let after_think = "<think>plan</think>{\"a\":\"<tool_call><think>not_reasoning</think>\"";
        for pieces in every_split(after_think) {
            let (r, c, t) = run(&pieces, true);
            assert_eq!(r, "plan", "{pieces:?}");
            assert_eq!(
                c, "{\"a\":\"<tool_call><think>not_reasoning</think>\"",
                "{pieces:?}"
            );
            assert!(t.is_empty(), "{pieces:?}: {t:?}");
        }
    }

    #[test]
    fn leading_brace_non_call_survives_as_content() {
        // A leading `{` that is NOT a valid bare-JSON call must be flushed as content, not dropped.
        let (_r, c, t) = run(
            &["{not json here, just prose that opens with a brace}"],
            true,
        );
        assert!(t.is_empty(), "non-call misparsed: {t:?}");
        assert!(c.contains("not json here"), "content dropped: {c:?}");
    }
}
