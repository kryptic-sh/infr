//! Stop sequences over a free reply: matched over all of it, or over what is outside its
//! reasoning ([`infr_server::GenParams::stop_outside_reasoning`]).

use std::collections::VecDeque;

/// The matcher of one reply's stop sequences, fed the reply's pieces in order. What it hands back
/// is the reply up to the stop sequence that fired, reasoning included.
pub(super) struct ReplyStops {
    stops: infr_server::LogprobStops,
    /// Where the reasoning is, `None` where the matcher reads everything.
    reasoning: Option<Reasoning>,
}

struct Reasoning {
    /// A splitter of the reply's own, ahead of the one that reads what the matcher releases: it
    /// is given every character, so it knows where the reasoning ends as the character arrives.
    splitter: infr_chat::ChatStream,
    /// Stop sequences pass the reasoning by. Off, they pass by what is no text of the reply only
    /// (a harmony message's header).
    outside_only: bool,
    /// Set while the reasoning has closed and only whitespace has followed, to the bytes of it
    /// passed by: the separator a model writes there, which a stop sequence such as a blank line
    /// would otherwise end the reply at. No more than [`infr_chat::REASONING_WS_MAX_BYTES`] of it.
    separating: Option<usize>,
    /// Text taken that may yet open a reasoning block ([`infr_chat::ChatStream::opening_len`]),
    /// so it is not yet known whether stop sequences read it.
    held: String,
    /// The log probabilities of each piece still held, with where in `held` the piece ends.
    entries: VecDeque<(usize, Vec<infr_chat::TokenLogprob>)>,
}

/// A stretch of the reply that is now known to be read by stop sequences or passed by.
struct Stretch {
    read: bool,
    text: String,
    /// The entries of the pieces that end in it.
    logprobs: Vec<infr_chat::TokenLogprob>,
}

impl Reasoning {
    /// Take the reply's next piece and hand back what is now known, in the reply's order.
    fn push(&mut self, piece: &str, logprobs: Vec<infr_chat::TokenLogprob>) -> Vec<Stretch> {
        let start = self.held.len();
        self.held.push_str(piece);
        self.entries.push_back((self.held.len(), logprobs));
        // Where in `held` each run read alike ends.
        let mut runs: Vec<(usize, bool)> = Vec::new();
        let mut known = 0;
        for (at, c) in piece.char_indices() {
            let end = start + at + c.len_utf8();
            let (before, texted) = (self.splitter.in_reasoning(), self.splitter.in_message());
            self.splitter.push(c.encode_utf8(&mut [0; 4]), &mut |_| {});
            let after = self.splitter.in_reasoning();
            // The markers' own characters are the reasoning's too, the ones held until now
            // included.
            let (to, read) = if !texted || !self.splitter.in_message() {
                (end, false)
            } else if !self.outside_only {
                (end, true)
            } else if before || after {
                self.separating = (!after).then_some(0);
                (end, false)
            } else if let Some(passed) = self.separating
                && c.is_whitespace()
                && passed + c.len_utf8() <= infr_chat::REASONING_WS_MAX_BYTES
            {
                self.separating = Some(passed + c.len_utf8());
                (end, false)
            } else {
                self.separating = None;
                (end - self.splitter.opening_len().min(end - known), true)
            };
            if to > known {
                match runs.last_mut() {
                    Some((last, same)) if *same == read => *last = to,
                    _ => runs.push((to, read)),
                }
                known = to;
            }
        }
        let mut from = 0;
        let stretches = runs
            .into_iter()
            .map(|(to, read)| {
                let mut logprobs = Vec::new();
                while let Some((_, of)) = self.entries.pop_front_if(|(end, _)| *end <= to) {
                    logprobs.extend(of);
                }
                let text = self.held[from..to].to_owned();
                from = to;
                Stretch {
                    read,
                    text,
                    logprobs,
                }
            })
            .collect();
        self.held.drain(..from);
        for (end, _) in &mut self.entries {
            *end -= from;
        }
        stretches
    }

    /// The reply is over: what is held opened nothing, so stop sequences read it.
    fn rest(&mut self) -> (String, Vec<infr_chat::TokenLogprob>) {
        let logprobs = self.entries.drain(..).flat_map(|(_, of)| of).collect();
        (std::mem::take(&mut self.held), logprobs)
    }
}

impl ReplyStops {
    /// Cuts at any of `stops`. With `splitter`, one built like the reply's own, they are matched
    /// only in the reply's text, outside its reasoning unless [`Self::read_reasoning`] is called.
    pub fn new(stops: Vec<String>, splitter: Option<infr_chat::ChatStream>) -> Self {
        let reasoning = splitter
            .filter(|_| !stops.is_empty())
            .map(|splitter| Reasoning {
                splitter,
                outside_only: true,
                separating: None,
                held: String::new(),
                entries: VecDeque::new(),
            });
        Self {
            stops: infr_server::LogprobStops::new(stops),
            reasoning,
        }
    }

    /// Have stop sequences read the reasoning too, so that the splitter only keeps them off what
    /// is no text of the reply.
    pub fn read_reasoning(&mut self) {
        if let Some(reasoning) = &mut self.reasoning {
            reasoning.outside_only = false;
        }
    }

    /// Text the reply's reader was given that the model did not write: a reasoning opener the
    /// prompt ends with.
    pub fn opened_by_the_prompt(&mut self, opener: &str) {
        if let Some(reasoning) = &mut self.reasoning {
            reasoning.splitter.push(opener, &mut |_| {});
        }
    }

    pub fn hit(&self) -> bool {
        self.stops.hit()
    }

    pub fn matched(&self) -> Option<&str> {
        self.stops.matched()
    }

    /// [`infr_server::LogprobStops::push`]. A stretch of reasoning goes out as it is, after what
    /// the matcher was holding: no stop sequence spans it. Text that may yet open a reasoning
    /// block waits until it is known which it is.
    pub fn push(
        &mut self,
        piece: &str,
        logprobs: Vec<infr_chat::TokenLogprob>,
    ) -> Vec<infr_server::TokenText> {
        let Some(reasoning) = &mut self.reasoning else {
            return self.stops.push(piece, logprobs);
        };
        // A piece without text holds nothing back, unless something is held already.
        if piece.is_empty() && reasoning.held.is_empty() {
            return self.stops.push(piece, logprobs);
        }
        let mut out = Vec::new();
        for stretch in reasoning.push(piece, logprobs) {
            if self.stops.hit() {
                break;
            }
            if stretch.read {
                out.extend(self.stops.push(&stretch.text, stretch.logprobs));
            } else {
                out.extend(self.stops.flush());
                out.push(infr_server::TokenText {
                    text: stretch.text,
                    logprobs: stretch.logprobs,
                });
            }
        }
        out
    }

    /// [`infr_server::LogprobStops::flush`], at the end of the reply.
    pub fn flush(&mut self) -> Vec<infr_server::TokenText> {
        let mut out = Vec::new();
        if let Some(reasoning) = &mut self.reasoning
            && !reasoning.held.is_empty()
        {
            let (text, logprobs) = reasoning.rest();
            out = self.stops.push(&text, logprobs);
        }
        out.extend(self.stops.flush());
        out
    }
}
