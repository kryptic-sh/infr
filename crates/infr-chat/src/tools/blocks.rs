//! The tool-call blocks of a text, of either dialect, found front to back.

use super::{HERMES_CLOSE, HERMES_OPEN, TC_CLOSE, TC_OPEN, pipe_block_end};

/// One `<tool_call>` or `<|tool_call>` block in a text.
pub struct CallBlock {
    /// Where its opener starts.
    pub at: usize,
    /// Where its body starts, just past the opener.
    pub body: usize,
    /// Just past its closer, `None` where it has none.
    pub end: Option<usize>,
}

/// What is already known of one dialect's markers in the text.
struct Dialect {
    open: &'static str,
    /// The first opener at or after the last place asked from.
    next: Option<usize>,
    /// No closer is left: one that is missing after an opener is missing after every later one.
    unclosed: bool,
    /// The last opener whose closer was looked for, with the end found: the same block is asked
    /// for again as long as the reader has not passed it.
    looked: Option<(usize, Option<usize>)>,
}

/// The blocks of one text. No marker is searched for twice over the same text, so that reading
/// every block of a reply that repeats an opener takes time in its length.
pub struct CallBlocks<'a> {
    text: &'a str,
    hermes: Dialect,
    pipe: Dialect,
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
        };
        let blocks = Self {
            text,
            hermes: dialect(HERMES_OPEN),
            pipe: dialect(TC_OPEN),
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

    /// The first block that opens at or after `from`, which no call goes back from.
    pub fn next(&mut self, from: usize) -> Option<CallBlock> {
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
        let dialect = if is_pipe {
            &mut self.pipe
        } else {
            &mut self.hermes
        };
        let at = dialect.next?;
        let body = at + dialect.open.len();
        if let Some((opener, end)) = dialect.looked
            && opener == at
        {
            return Some(CallBlock { at, body, end });
        }
        let end = if dialect.unclosed {
            None
        } else {
            let end = if is_pipe {
                pipe_block_end(text, body).map(|c| c + TC_CLOSE.len())
            } else {
                text[body..]
                    .find(HERMES_CLOSE)
                    .map(|c| body + c + HERMES_CLOSE.len())
            };
            #[cfg(test)]
            {
                self.searched += end.unwrap_or(text.len()) - body;
            }
            dialect.unclosed = end.is_none();
            end
        };
        dialect.looked = Some((at, end));
        Some(CallBlock { at, body, end })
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
