//! The tool-call blocks of a text, of either dialect, found front to back.

use super::pipe::STR_DELIM;
use super::{HERMES_CLOSE, HERMES_OPEN, TC_CLOSE, TC_OPEN, pipe_block_end};

mod reading;

pub use reading::{Body, Found};

/// One `<tool_call>` or `<|tool_call>` block in a text.
pub struct CallBlock {
    /// Where its opener starts.
    pub at: usize,
    /// Where its body starts, just past the opener.
    pub body: usize,
    /// Just past its closer, `None` where it has none.
    pub end: Option<usize>,
}

/// The opener of a block.
struct Opener {
    at: usize,
    body: usize,
    /// It is a `<|tool_call>`.
    is_pipe: bool,
}

/// What is already known of one dialect's markers in the text.
struct Dialect {
    open: &'static str,
    /// The first opener at or after the last place asked from.
    next: Option<usize>,
    /// No `</tool_call>` is left: one missing after an opener is missing after every later one.
    /// A `<|tool_call>` block's end depends on the strings, so it has [`CallBlocks::quoted`].
    unclosed: bool,
    /// The last opener whose closer was looked for, with the end found: the same block is asked
    /// for again as long as the reader has not passed it.
    looked: Option<(usize, Option<usize>)>,
    /// The last closer of the text, once looked for.
    last_closer: Option<Option<usize>>,
}

/// The blocks of one text. No marker is searched for twice over the same text, so that reading
/// every block of a reply that repeats an opener takes time in its length.
pub struct CallBlocks<'a> {
    text: &'a str,
    hermes: Dialect,
    pipe: Dialect,
    /// A `<|tool_call>` body that found no closer, or a later one like it: how far the string
    /// delimiters after that body are counted, and whether their number is odd.
    quoted: Option<(usize, bool)>,
    /// Bytes looked through so far.
    #[cfg(test)]
    searched: usize,
}

impl<'a> CallBlocks<'a> {
    pub fn new(text: &'a str) -> Self {
        let dialect = |open| Dialect {
            open,
            next: text.find(open),
            unclosed: false,
            looked: None,
            last_closer: None,
        };
        let blocks = Self {
            text,
            hermes: dialect(HERMES_OPEN),
            pipe: dialect(TC_OPEN),
            quoted: None,
            #[cfg(test)]
            searched: 0,
        };
        #[cfg(test)]
        let blocks = {
            let looked = |d: &Dialect| d.next.map_or(text.len(), |at| at + d.open.len());
            Self {
                searched: looked(&blocks.hermes) + looked(&blocks.pipe),
                ..blocks
            }
        };
        blocks
    }

    /// Bytes looked through so far, for the tests of what reading a text costs.
    #[cfg(test)]
    pub fn searched(&self) -> usize {
        self.searched
    }

    fn count(&mut self, _bytes: usize) {
        #[cfg(test)]
        {
            self.searched += _bytes;
        }
    }

    /// The first block that opens at or after `from`, which no call goes back from.
    pub fn next(&mut self, from: usize) -> Option<CallBlock> {
        let opener = self.opener(from)?;
        let end = self.end(&opener);
        Some(CallBlock {
            at: opener.at,
            body: opener.body,
            end,
        })
    }

    /// [`CallBlocks::next`] without looking for the closer.
    fn opener(&mut self, from: usize) -> Option<Opener> {
        let text = self.text;
        for dialect in [&mut self.hermes, &mut self.pipe] {
            if dialect.next.is_some_and(|at| at < from) {
                let found = text[from..].find(dialect.open).map(|at| from + at);
                #[cfg(test)]
                {
                    self.searched += found.map_or(text.len(), |at| at + dialect.open.len()) - from;
                }
                dialect.next = found;
            }
        }
        let is_pipe = match (self.hermes.next, self.pipe.next) {
            (Some(hermes), Some(pipe)) => pipe < hermes,
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (None, None) => return None,
        };
        let dialect = if is_pipe { &self.pipe } else { &self.hermes };
        let at = dialect.next?;
        Some(Opener {
            at,
            body: at + dialect.open.len(),
            is_pipe,
        })
    }

    /// Just past `opener`'s closer, `None` where it has none.
    fn end(&mut self, opener: &Opener) -> Option<usize> {
        let &Opener { at, body, is_pipe } = opener;
        let dialect = if is_pipe { &self.pipe } else { &self.hermes };
        if let Some((asked, end)) = dialect.looked
            && asked == at
        {
            return end;
        }
        let end = if is_pipe {
            self.pipe_end(opener)
        } else {
            self.hermes_end(body)
        };
        let dialect = if is_pipe {
            &mut self.pipe
        } else {
            &mut self.hermes
        };
        dialect.looked = Some((at, end));
        end
    }

    /// [`CallBlocks::end`] of a `<tool_call>` body.
    fn hermes_end(&mut self, body: usize) -> Option<usize> {
        if self.hermes.unclosed {
            return None;
        }
        let text = self.text;
        let end = text[body..]
            .find(HERMES_CLOSE)
            .map(|c| body + c + HERMES_CLOSE.len());
        self.count(end.unwrap_or(text.len()) - body);
        self.hermes.unclosed = end.is_none();
        end
    }

    /// [`CallBlocks::end`] of a `<|tool_call>` block, as [`pipe_block_end`] finds it. Openers are
    /// asked for front to back, so `body` never goes back.
    fn pipe_end(&mut self, opener: &Opener) -> Option<usize> {
        // Without a closer after the opener there is no end, whatever the delimiters say, at this
        // one or any later.
        if !self.has_closer(opener) {
            return None;
        }
        let text = self.text;
        let body = opener.body;
        let Some((counted, odd)) = self.quoted else {
            let end = pipe_block_end(text, body).map(|c| c + TC_CLOSE.len());
            self.count(end.unwrap_or(text.len()) - body);
            if end.is_none() {
                self.quoted = Some((body, false));
            }
            return end;
        };
        // After a body with no closer, every later closer has an odd number of delimiters before
        // it. So an even number between the two bodies leaves every closer in a string, and an
        // odd number leaves none in one.
        let odd = odd != (text[counted..body].matches(STR_DELIM).count() % 2 == 1);
        self.count(body - counted);
        self.quoted = Some((body, odd));
        if !odd {
            return None;
        }
        let end = text[body..]
            .find(TC_CLOSE)
            .map(|c| body + c + TC_CLOSE.len());
        self.count(end.unwrap_or(text.len()) - body);
        end
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block of `text`, read on from its body where it has no closer, as a reader that
    /// takes such an opener for text does.
    fn walk(text: &str) -> (usize, usize) {
        let mut blocks = CallBlocks::new(text);
        let (mut from, mut count) = (0, 0);
        while let Some(block) = blocks.next(from) {
            from = block.end.unwrap_or(block.body);
            count += 1;
        }
        (count, blocks.searched)
    }

    /// Both dialects' openers and closers are each looked for once over the text, whatever
    /// repeats, so the bytes looked through stay a multiple of its length.
    #[test]
    fn a_repeated_opener_is_read_in_time_linear_in_the_text() {
        const BLOCKS: usize = 1000;
        for block in [
            HERMES_OPEN.to_owned(),
            TC_OPEN.to_owned(),
            format!("{HERMES_OPEN}{HERMES_CLOSE}"),
            format!("{TC_OPEN}{TC_CLOSE}"),
            format!("{HERMES_OPEN}{TC_OPEN}"),
        ] {
            let text = block.repeat(BLOCKS);
            let (count, searched) = walk(&text);
            assert!(count >= BLOCKS, "{block}: {count}");
            assert!(searched <= 4 * text.len(), "{block}: {searched}");
        }
    }

    /// Asking again from before an opener does not look for its closer again.
    #[test]
    fn a_block_looked_at_again_is_not_searched_again() {
        for (open, close) in [(HERMES_OPEN, HERMES_CLOSE), (TC_OPEN, TC_CLOSE)] {
            let lead = " ".repeat(100);
            let text = format!("{lead}{open}{}{close}", "x".repeat(10_000));
            let mut blocks = CallBlocks::new(&text);
            let ends: Vec<_> = (0..lead.len())
                .map(|from| blocks.next(from).expect("the block").end)
                .collect();
            assert!(
                ends.iter().all(|&e| e == Some(text.len())),
                "{open}: {ends:?}"
            );
            assert!(
                blocks.searched <= 4 * text.len(),
                "{open}: {}",
                blocks.searched
            );
        }
    }

    /// A string that holds every closer after one opener is not open at the next one, so the two
    /// blocks' ends are found apart, in time linear in the text.
    #[test]
    fn a_block_with_no_end_does_not_settle_the_end_of_the_next() {
        let delim = STR_DELIM;
        let text = format!("{TC_OPEN}{delim}{TC_OPEN} {TC_CLOSE}");
        let mut blocks = CallBlocks::new(&text);
        let first = blocks.next(0).expect("the first opener");
        assert_eq!(first.end, None);
        let second = blocks.next(first.body).expect("the second opener");
        assert_eq!(second.end, Some(text.len()));

        let many = format!("{TC_OPEN}{delim}{delim}").repeat(1000) + delim + TC_CLOSE;
        let (count, searched) = walk(&many);
        assert_eq!(count, 1000);
        assert!(searched <= 4 * many.len(), "{searched}");
    }

    #[test]
    fn a_missing_closer_of_one_dialect_leaves_the_other_s_blocks_closed() {
        let text = format!("{TC_OPEN} x {HERMES_OPEN}{HERMES_CLOSE} {TC_OPEN}");
        let mut blocks = CallBlocks::new(&text);
        let first = blocks.next(0).expect("the pipe opener");
        assert_eq!(first.end, None);
        let second = blocks.next(first.body).expect("the closed block");
        assert!(second.end.is_some());
        let third = blocks.next(second.end.unwrap()).expect("the last opener");
        assert_eq!(third.end, None);
        assert!(blocks.next(third.body).is_none());
    }
}
