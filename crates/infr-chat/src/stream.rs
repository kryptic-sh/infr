//! Streaming reasoning/content splitter — THE single place model output is separated into
//! reasoning vs answer (vs tool calls) as it streams. `infr run` (display styling), `infr serve`
//! (OpenAI deltas) and the history stripper all consume this module, so every thinking model is
//! exposed the same way on every surface; a new reasoning format (e.g. channel markers) lands
//! here once and everywhere at once.

mod bare_json;
mod call_end;
mod call_limit;
mod cohere;
mod harmony;
mod marked;
mod mistral;
mod reasoning_tokens;
pub mod think_gate;

use crate::tools::ObjectScan;
use bare_json::Following;
use call_end::CallEnd;
pub use call_limit::one_call_prefix;
use call_limit::{CallLimit, partial_opener};
use cohere::CohereStream;
pub use cohere::{parse_cohere, parse_cohere_first};
use harmony::HarmonyStream;
pub use harmony::parse_harmony;
use marked::Marked;
use mistral::MarkedStream;
pub use mistral::{parse_marked, parse_marked_first};

use think_gate::{LEADING_WS, LeadingThink, THINK_OPEN, ThinkGate, leading_think};

/// The most whitespace next to a reasoning block that stop sequences pass by: at a reply's start,
/// where [`ChatStream::opening_len`] counts it as part of an opener still to come, and between a
/// closer and the answer. A model writes a few line breaks in either place at most, so this leaves
/// ample room, while a model stuck on them is soon stopped.
pub const REASONING_WS_MAX_BYTES: usize = 64;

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
    /// A forced custom tool call whose raw `input` string was generated directly under a custom
    /// tool's text or grammar format rather than wrapped in JSON arguments.
    CustomToolCall {
        name: String,
        input: String,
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
    /// The bytes of whitespace the reply starts with, as far as [`ChatStream::opening_len`] has
    /// read them.
    leading_ws: usize,
    // The whitespace the content emitted so far ends in (empty when it ends in a word), or `None`
    // before any content: what a removed call's leading gap is judged against.
    shown_gap: Option<String>,
    // The request's declared tools, or `None` when tool calls are not parsed at all.
    tools: Option<crate::ToolSchemas>,
    // Per-marker cursors so `emit` doesn't re-`find` from offset 0 over the whole buffer on every
    // pushed piece (which would be O(n²) across a response). Each caches the first hit once found and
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
    /// The bytes of [`ChatStream::raw`] that went out as reasoning, for
    /// [`ChatStream::reasoning_tokens`].
    reasoned: Ranges,
    /// How the model writes its calls ([`ChatStream::new`]).
    format: crate::OutputFormat,
    /// The reader of a reply marked with control tokens ([`crate::markers`]): a harmony's or a
    /// Cohere2MoE's from the start, a Mistral-format one's from its first marker on.
    marked: Option<Marked>,
    /// The calls the reply may still make ([`ChatStream::single_call`]).
    calls: CallLimit,
    /// Where the content region the last [`ChatStream::emit`] read starts, `None` while there
    /// is none.
    content_at: Option<usize>,
    /// The search for the end of the one call ([`ChatStream::call_complete`]).
    call_end: CallEnd,
}

use reasoning_tokens::Ranges;

/// The bytes of [`ChatStream::raw`] one group of sampled tokens produced, with their log
/// probabilities.
#[derive(Clone, Debug)]
struct TokenSpan {
    start: usize,
    end: usize,
    lps: Vec<crate::TokenLogprob>,
}

/// Where a stream's deltas go, with the token log probabilities still waiting for theirs.
struct Sink<'a> {
    on_delta: &'a mut dyn FnMut(Delta),
    logprobs: &'a mut Vec<TokenSpan>,
    reasoned: &'a mut Ranges,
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
    following: Following,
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
            let Some(c) = raw[i..].chars().next() else {
                break;
            };
            // A character's first byte says all a brace scan needs of it.
            let b = bytes[i];
            self.scanned += c.len_utf8();
            match self.head {
                BareHead::Pending if c.is_whitespace() => {}
                BareHead::Pending => match b {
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
    /// `format` is how the model writes its calls, [`crate::OutputFormat::Tagged`] where there is
    /// no template to say: a harmony or Cohere2MoE reply is read by its control-token markers
    /// from the start, a Mistral-format one from its first marker on, and in any other format
    /// they are dropped, as other control tokens are.
    pub fn new(
        tools: Option<crate::ToolSchemas>,
        thinking: bool,
        format: crate::OutputFormat,
    ) -> Self {
        let marked = match format {
            crate::OutputFormat::Harmony => {
                Some(Marked::Harmony(HarmonyStream::new(tools.clone())))
            }
            crate::OutputFormat::Cohere2Moe => {
                Some(Marked::Cohere(CohereStream::new(tools.clone())))
            }
            crate::OutputFormat::Tagged | crate::OutputFormat::Mistral { .. } => None,
        };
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
            reasoned: Ranges::default(),
            format,
            marked,
            leading_ws: 0,
            calls: CallLimit::default(),
            content_at: None,
            call_end: CallEnd::default(),
        }
    }

    /// With `single`, the reply makes one call at most: the first complete one. Later ones are
    /// dropped, a call started after it and not finished included, while the text between and
    /// after them stays content.
    #[must_use]
    pub fn single_call(mut self, single: bool) -> Self {
        self.calls.single = single;
        match &mut self.marked {
            Some(Marked::Harmony(harmony)) => harmony.calls.single = single,
            Some(Marked::Cohere(cohere)) => cohere.calls.single = single,
            Some(Marked::Mistral(_)) | None => {}
        }
        self
    }

    /// The tools the request declares, callable or not. Their names lengthen what a harmony
    /// header may be, and nothing else: a call's header holds one, which is otherwise read as
    /// text past a bound.
    #[must_use]
    pub fn header_names(mut self, declared: &crate::ToolSchemas) -> Self {
        if let Some(Marked::Harmony(harmony)) = &mut self.marked {
            harmony.header_names(declared);
        }
        self
    }

    /// Tells the reader that the reply it is about to [`finish`](Self::finish) was stopped
    /// before the model ended it: a call whose arguments had not begun is then none.
    pub fn cut_short(&mut self) {
        match &mut self.marked {
            Some(Marked::Harmony(harmony)) => harmony.cut = true,
            Some(Marked::Cohere(cohere)) => cohere.cut = true,
            Some(Marked::Mistral(_)) | None => {}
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
        match self.format {
            crate::OutputFormat::Tagged => {
                let piece = crate::markers::strip_markers(piece);
                self.push_plain(&piece, logprobs, on_delta);
            }
            crate::OutputFormat::Mistral { .. } => {
                if let Some((piece, logprobs)) = self.hand_over(piece, logprobs, on_delta) {
                    self.push_plain(piece, logprobs, on_delta);
                }
            }
            crate::OutputFormat::Harmony | crate::OutputFormat::Cohere2Moe => {
                if let Some(marked) = &mut self.marked {
                    marked.push(piece, logprobs, on_delta);
                }
            }
        }
    }

    /// Give `piece` to the marked reader if one is reading, or if `piece` holds the reply's first
    /// marker: what comes before it is read to its end as a reply of its own. Returns the piece
    /// back when it is not the marked reader's.
    fn hand_over<'a>(
        &mut self,
        mut piece: &'a str,
        mut logprobs: Vec<crate::TokenLogprob>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> Option<(&'a str, Vec<crate::TokenLogprob>)> {
        if self.marked.is_none() {
            let Some(at) = piece.find(|c| crate::markers::Marker::from_char(c).is_some()) else {
                return Some((piece, logprobs));
            };
            if at > 0 {
                // The entries are of the tokens that spelled this: a marker's own has no text.
                self.push_plain(&piece[..at], std::mem::take(&mut logprobs), on_delta);
                piece = &piece[at..];
            }
            self.emit(true, on_delta);
            self.logprobs.clear();
            let mut marked = MarkedStream::new(self.tools.clone(), self.raw.len());
            marked.calls = self.calls;
            self.marked = Some(Marked::Mistral(marked));
        }
        if let Some(marked) = &mut self.marked {
            marked.push(piece, logprobs, on_delta);
        }
        None
    }

    fn push_plain(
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
        self.push_with_logprobs(piece, Vec::new(), on_delta);
    }

    /// Whether the reply is read as harmony, so that its raw text is protocol and no text of it
    /// can be shown as it is.
    #[must_use]
    pub fn is_harmony(&self) -> bool {
        self.format == crate::OutputFormat::Harmony
    }

    /// Whether the text pushed so far ends inside text of the reply, not the header of a harmony
    /// message: stop sequences read nothing else.
    #[must_use]
    pub fn in_message(&self) -> bool {
        match &self.marked {
            Some(Marked::Harmony(harmony)) => harmony.in_message(),
            Some(Marked::Mistral(_)) | Some(Marked::Cohere(_)) | None => true,
        }
    }

    /// Whether the text pushed so far ends inside a reasoning block: one is open and its closer
    /// has not arrived whole.
    #[must_use]
    pub fn in_reasoning(&self) -> bool {
        if let Some(marked) = &self.marked {
            return marked.in_reasoning();
        }
        if channel_thought_head(&self.raw).is_some() {
            return self.cur_final.off.is_none();
        }
        self.think_gate.opened_at().is_some() && self.cur_think_close.off.is_none()
    }

    /// How many bytes at the end of the text pushed so far may yet turn out to open a reasoning
    /// block: an opener that has not arrived whole and, where it would open the reply, the
    /// whitespace before it, up to [`REASONING_WS_MAX_BYTES`] of it. Zero once a block has
    /// opened.
    #[must_use]
    pub fn opening_len(&mut self) -> usize {
        if self.marked.is_some()
            || self.think_gate.opened_at().is_some()
            || channel_thought_head(&self.raw).is_some()
        {
            return 0;
        }
        // Only what came since the last call is walked: the reply's leading whitespace once.
        let rest = self.raw[self.leading_ws..].trim_start_matches(LEADING_WS);
        self.leading_ws = self.raw.len() - rest.len();
        if THINK_OPEN.starts_with(rest) {
            return if self.leading_ws <= REASONING_WS_MAX_BYTES {
                self.raw.len()
            } else {
                rest.len()
            };
        }
        if CHANNEL_THOUGHT.iter().any(|m| m.starts_with(&self.raw)) {
            return self.raw.len();
        }
        if !self.thinking {
            return 0;
        }
        // With thinking on a block may open later in the reply.
        let (raw, opener) = (self.raw.as_bytes(), THINK_OPEN.as_bytes());
        (1..opener.len())
            .rev()
            .find(|&n| raw.ends_with(&opener[..n]))
            .unwrap_or(0)
    }

    /// Flush the held-back tails (no marker can still be forming) and settle every stretch that
    /// streaming held back from a tool-call opener: its calls fire, or it is emitted as content
    /// when it holds none.
    pub fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        match &mut self.marked {
            Some(marked) => marked.finish(on_delta),
            None => self.emit(true, on_delta),
        }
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
    /// object, and inside objects that follow it, are ignored — [`ThinkGate`] gates the first:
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
        let from = match self.bare.end {
            Some(_) => self.bare.past_objects(&self.raw)?,
            None => cs,
        };
        let hermes = self.cur_tool.find_from(&self.raw, TL, from);
        let pipe = self.cur_pipe.find_from(&self.raw, PIPE, from);
        [hermes, pipe].into_iter().flatten().min()
    }

    fn emit(&mut self, final_flush: bool, on_delta: &mut dyn FnMut(Delta)) {
        let mut logprobs = std::mem::take(&mut self.logprobs);
        let mut reasoned = std::mem::take(&mut self.reasoned);
        self.emit_with(
            final_flush,
            &mut Sink {
                on_delta,
                logprobs: &mut logprobs,
                reasoned: &mut reasoned,
            },
        );
        self.logprobs = logprobs;
        self.reasoned = reasoned;
    }

    fn emit_with(&mut self, final_flush: bool, out: &mut Sink<'_>) {
        const TO: &str = "<think>";
        const TC: &str = "</think>";
        // Gemma 4's channel-format head (`<|channel>thought…<channel|>answer`): reasoning runs
        // from after the thought marker to the final-answer marker, content after it. While the
        // head could still be a forming marker, hold everything back.
        const FINAL: &str = "<channel|>";
        self.content_at = None;
        if let Some(hm) = channel_thought_head(&self.raw) {
            let (r_end, hold, c_start) = match self.cur_final.find(&self.raw, FINAL) {
                Some(f) => (f, false, Some(f + FINAL.len())),
                None => (self.raw.len(), !final_flush, None),
            };
            emit_region(&self.raw, hm, r_end, hold, &mut self.sent_r, true, out);
            if let Some(cs) = c_start {
                self.emit_content(cs, final_flush, out);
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
                // An object the reply opens with may hold this `<think>`.
                self.calls
                    .note_held(crate::tools::reading_start(&self.raw[..to]).1);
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
            let leading_ws = self.sent_lead == 0
                && stop < end
                && stop > 0
                && stop <= REASONING_WS_MAX_BYTES
                && is_marked_opener(&self.raw[stop..])
                && self.raw[0..stop].trim().is_empty();
            if !leading_ws {
                let from = self.sent_lead;
                emit_region(&self.raw, 0, stop, false, &mut self.sent_lead, false, out);
                note_shown(&mut self.shown_gap, &self.raw[from..self.sent_lead]);
            }
            // The lead-in ends at `<think>`, so a stretch held at an opener in it is complete the
            // moment the opener arrives: settle it now, ahead of the reasoning that follows it.
            // Content follows after the reasoning, so its end is not the reply's.
            if let (true, Some(tools)) = (unsent && stop < end, &self.tools) {
                let held_from = if leading_ws { 0 } else { stop };
                settle_held(
                    &self.raw[held_from..end],
                    Rules {
                        tools,
                        thinking: self.thinking,
                    },
                    &mut self.shown_gap,
                    false,
                    out,
                    held_from,
                    &mut self.calls,
                );
                self.sent_lead = end;
            }
        }
        // A cut-off call past the one allowed runs to the end of the reply: all from there on is
        // its text, what reads as reasoning included.
        if self.calls.is_cut() {
            return;
        }
        // Reasoning region: between `<think>` and `</think>` (or end, while still thinking).
        if let Some(to) = think_open {
            let rs = to + TO.len();
            let (r_end, hold) = match think_close {
                Some(tc) => (tc, false),
                None => (self.raw.len(), !final_flush),
            };
            emit_region(&self.raw, rs, r_end, hold, &mut self.sent_r, true, out);
        }
        // Content region: after `</think>` (or from the start when there's no `<think>` at all), up to
        // a tool-call opener (whose block is buffered, not streamed) or the end.
        let c_start = match think_close {
            Some(tc) => Some(tc + TC.len()),
            None if think_open.is_none() => Some(0),
            None => None,
        };
        if let Some(cs) = c_start {
            self.emit_content(cs, final_flush, out);
        }
    }

    /// Stream the content region starting at `cs` up to its first tool-call opener. On the final
    /// flush the stretch from that opener on is settled ([`settle_held`]).
    ///
    /// Pure whitespace before a tool call when no content has been emitted yet is held back and
    /// settled with the call: otherwise emitting `"\n\n"` between `</think>` and `<tool_call>`
    /// leaves a spurious whitespace-only `content` that makes templates like Qwen3's insert an
    /// extra newline on replay and lose the KV prefix cache from `<tool_call>` onwards.
    fn emit_content(&mut self, cs: usize, final_flush: bool, out: &mut Sink<'_>) {
        self.content_at = Some(cs);
        let tool_open = self.tool_open_at(cs, final_flush).filter(|&t| t >= cs);
        if !final_flush && tool_open.is_none() && self.sent_c == 0 && self.tools.is_some() {
            let rest = self.raw[cs..].trim_start();
            let ws = self.raw[cs..].len() - rest.len();
            if ws <= REASONING_WS_MAX_BYTES && could_be_marked_opener(rest) {
                return;
            }
        }
        let leading_ws_before_tool = self.sent_c == 0
            && tool_open.is_some_and(|t| {
                t > cs
                    && t - cs <= REASONING_WS_MAX_BYTES
                    && is_marked_opener(&self.raw[t..])
                    && self.raw[cs..t].trim().is_empty()
            });
        let (c_end, hold) = match tool_open {
            Some(_) if leading_ws_before_tool => (cs, false),
            Some(t) => (t, false),
            None if final_flush && self.calls.is_spent() => (self.cut_off_call(cs), false),
            None => (self.raw.len(), !final_flush),
        };
        if !leading_ws_before_tool {
            let from = cs + self.sent_c;
            emit_region(&self.raw, cs, c_end, hold, &mut self.sent_c, false, out);
            note_shown(&mut self.shown_gap, &self.raw[from..cs + self.sent_c]);
        }
        if let (true, Some(t), Some(tools)) = (final_flush, tool_open, &self.tools) {
            let held_from = if leading_ws_before_tool { cs } else { t };
            settle_held(
                &self.raw[held_from..],
                Rules {
                    tools,
                    thinking: self.thinking,
                },
                &mut self.shown_gap,
                true,
                out,
                held_from,
                &mut self.calls,
            );
        }
    }

    /// Where a call that the reply's end cut off begins in the content region at `cs`, which no
    /// opener holds: a JSON object the region opens with and leaves open, or the start of an
    /// opener at its very end. The buffer's length when there is neither.
    fn cut_off_call(&self, cs: usize) -> usize {
        match self.bare.head {
            BareHead::Open(at) if self.bare.cs == Some(cs) => at,
            _ => cs + partial_opener(&self.raw[cs..]),
        }
    }
}

fn is_marked_opener(s: &str) -> bool {
    s.starts_with("<tool_call>") || s.starts_with("<|tool_call>")
}

fn could_be_marked_opener(s: &str) -> bool {
    "<tool_call>".starts_with(s) || "<|tool_call>".starts_with(s)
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
/// rest fires (after the stretch's text, in the order written), and what is not a call is emitted
/// as content verbatim:
/// prose around the calls, and any block that did not parse (see
/// [`crate::parse_hermes_tool_calls`]) — nothing the model wrote is dropped, and a stretch with no
/// call is emitted byte for byte.
///
/// Once a block holds the rest of a stretch of text, no later one is read for calls, what
/// reasoning split off included.
///
/// Where `limit` allows the reply one call, the calls after it are removed too. A call started
/// after it and not finished ends the reply where it starts ([`CallLimit::sendable`]).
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
    out: &mut Sink<'_>,
    base: usize,
    limit: &mut CallLimit,
) {
    let Rules { tools, thinking } = rules;
    let mut fired = Vec::new();
    let spans = reasoning_spans(held, thinking);
    let count = spans.len();
    // Only the stretch's last text span can end the reply; an earlier one is followed by more.
    let last_text = spans.iter().rposition(|s| matches!(s, Span::Text(..)));
    for (i, span) in spans.into_iter().enumerate() {
        if limit.is_cut() {
            break;
        }
        let (at, text) = match span {
            Span::Reasoning(off, r) => {
                if !r.is_empty() {
                    out.reasoned.push(base + off, base + off + r.len());
                    (out.on_delta)(Delta::Reasoning(r.to_owned()));
                }
                continue;
            }
            Span::Text(off, t) => (base + off, t),
        };
        let sendable = limit.sendable(text, tools, at_end && i + 1 == count);
        let text = &text[..sendable];
        // Each model replies in its own dialect, so the parser tries every one: hermes JSON,
        // qwen3.5/3.6 XML, gemma pipe-marker and llama3 bare JSON. It records where kept bytes
        // came from only when there are entries to place.
        let (clean, calls, held) = if limit.is_held() {
            Default::default()
        } else if out.logprobs.is_empty() {
            let (clean, calls, held) = crate::tools::read_tool_calls::<()>(text, tools);
            (
                crate::tools::Traced {
                    text: clean.text,
                    origin: crate::tools::Origins::new(),
                },
                calls,
                held,
            )
        } else {
            crate::tools::read_tool_calls::<crate::tools::Origins>(text, tools)
        };
        limit.note_held(held);
        let content = if calls.is_empty() {
            // Emitted verbatim, so the entries of the tokens it holds ride it. Before a call
            // that cut the reply it ends the reply, and takes no gap with it.
            let text = if limit.is_cut() {
                text.trim_end()
            } else {
                text
            };
            if !text.is_empty() {
                emit_logprobs(out, |s| s.start < at + text.len() && s.end > at);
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
            if limit.is_cut() || (at_end && closes_with_cut && Some(i) == last_text) {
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
                    out,
                    // `kept` ascends: the parser keeps bytes in their order.
                    |s| {
                        kept.get(kept.partition_point(|&o| o < s.start))
                            .is_some_and(|&o| o < s.end)
                    },
                );
            }
            &clean.text[lo..hi]
        };
        if !content.is_empty() {
            note_shown(shown_gap, content);
            (out.on_delta)(Delta::Content(content.to_owned()));
        }
        fired.extend(calls.into_iter().filter(|_| limit.admit()));
    }
    // The rest of the stretch is reasoning, markers or calls, none of which is content. A group
    // that runs on past the stretch's end stays for the content it may still reach.
    let end = base + held.len();
    out.logprobs.retain(|s| s.start < base || s.end > end);
    for call in fired {
        (out.on_delta)(Delta::ToolCall {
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
        .map_or_else(|| clean.len().min(text.len()), |((i, _), _)| i);
    let tail = text
        .char_indices()
        .rev()
        .zip(clean.chars().rev())
        .find(|((_, a), b)| a != b)
        .map_or_else(
            || text.len() - clean.len().min(text.len()),
            |((i, a), _)| i + a.len_utf8(),
        );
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
    Reasoning(usize, &'a str),
}

/// `text` split at its `<think>…</think>` spans (an unclosed one runs to the end), in order. A
/// `<think>` inside a tool-call block that closes, or inside the leading JSON object, is argument
/// text and opens nothing; a block or object with no closer is split from its opener on, as
/// [`ThinkGate`] does on the final flush (an object that never closes gates nothing, blocks in it
/// included). With `thinking` off only a `<think>` the text opens with is one, and nothing after
/// its `</think>` is ([`ThinkGate`] follows the same rule).
fn reasoning_spans(text: &str, thinking: bool) -> Vec<Span<'_>> {
    spans_over(&mut crate::tools::CallBlocks::new(text), text, thinking)
}

/// [`reasoning_spans`] over the tool-call blocks of `text`, read once for all its spans.
fn spans_over<'a>(
    blocks: &mut crate::tools::CallBlocks<'_>,
    text: &'a str,
    thinking: bool,
) -> Vec<Span<'a>> {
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
                Leading::Closed(end) => think_outside_calls(blocks, text, at + end),
                Leading::Unclosed(open) => {
                    text[at + open + 1..].find(TO).map(|o| at + open + 1 + o)
                }
                Leading::No => think_outside_calls(blocks, text, at),
            }
        };
        let Some(o) = opener else { break };
        out.push(Span::Text(at, &text[at..o]));
        let inner = o + TO.len();
        let Some(c) = text[inner..].find(TC) else {
            out.push(Span::Reasoning(inner, &text[inner..]));
            return out;
        };
        out.push(Span::Reasoning(inner, &text[inner..inner + c]));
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
    let lo = text.len() - text.trim_start().len();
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

/// The first `<think>` in `text[from..]` that no tool-call block that closes contains. `blocks`
/// are those of `text`, and `from` never goes back from one call to the next.
fn think_outside_calls(
    blocks: &mut crate::tools::CallBlocks<'_>,
    text: &str,
    mut from: usize,
) -> Option<usize> {
    const TO: &str = think_gate::THINK_OPEN;
    loop {
        let think = from + text[from..].find(TO)?;
        let Some(block) = blocks.next(from).filter(|b| b.at < think) else {
            return Some(think);
        };
        match block.end {
            // The block closes: its text, `<think>` included, is the call's.
            Some(end) => from = end,
            // No closer: judged from its opener on.
            None => return text[block.body..].find(TO).map(|t| block.body + t),
        }
    }
}

/// The heads that put a reply in Gemma 4's channel format (E2B, DiffusionGemma): reasoning after
/// the thought marker, the answer after `<channel|>`. Harmony is another format
/// ([`crate::OutputFormat::Harmony`]).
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
fn emit_logprobs(out: &mut Sink<'_>, in_content: impl Fn(&TokenSpan) -> bool) {
    let Sink {
        on_delta, logprobs, ..
    } = out;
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
fn emit_region(
    raw: &str,
    region_start: usize,
    region_end: usize,
    hold: bool,
    sent: &mut usize,
    reasoning: bool,
    out: &mut Sink<'_>,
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
    if !reasoning
        && !(!hold && end == region_end)
        && let Some(s) = out.logprobs.iter().find(|s| s.start < end && s.end > end)
    {
        if s.start <= abs {
            return;
        }
        end = s.start;
    }
    while end > abs && !raw.is_char_boundary(end) {
        end -= 1;
    }
    if end <= abs {
        return;
    }
    if reasoning {
        out.reasoned.push(abs, end);
        // A group wholly inside reasoning that has gone out can never be content: forget it now,
        // so a long reasoning span does not leave every content delta scanning its tokens.
        out.logprobs
            .retain(|s| s.start < region_start || s.end > end);
    } else {
        emit_logprobs(out, |s| s.start < end && s.end > abs);
    }
    let text = &raw[abs..end];
    if text.is_empty() {
        return;
    }
    (out.on_delta)(if reasoning {
        Delta::Reasoning(text.to_owned())
    } else {
        Delta::Content(text.to_owned())
    });
    *sent += text.len();
}

#[cfg(test)]
#[path = "stream/stream_tests.rs"]
mod chat_stream_tests;

#[cfg(test)]
#[path = "stream/reading_order_tests.rs"]
mod reading_order_tests;
