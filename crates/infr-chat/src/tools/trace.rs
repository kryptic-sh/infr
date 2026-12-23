//! Removing parsed calls from a reply, and tracing where the bytes that stay came from.

/// [`remove_spans_traced`] on plain text, for the tests.
#[cfg(test)]
pub(super) fn remove_spans(text: &str, spans: Vec<(usize, usize)>) -> String {
    remove_spans_traced(text, &(), spans).text
}

/// Remove the given byte `spans` (non-overlapping, on char boundaries) from `text` — the shared
/// removal machinery both tool-call parsers use — carrying `origin` along for the bytes that
/// survive. Where a removed span sat between whitespace on both sides, one gap survives, not two:
/// the side holding a line break (the longer, if both do), so a call on its own line vanishes
/// without joining the paragraphs around it, and otherwise a single space, so an inline call
/// leaves one.
pub(super) fn remove_spans_traced<O: Trace>(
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
pub trait Trace: Default {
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
pub type Origins = Vec<Option<usize>>;

impl Trace for Origins {
    fn identity(len: usize) -> Self {
        (0..len).map(Some).collect()
    }
    fn copy(&mut self, src: &Self, range: std::ops::Range<usize>) {
        self.extend_from_slice(&src[range]);
    }
    fn truncate(&mut self, len: usize) {
        // `Vec`'s own `truncate`, not this one: a type's own methods win over its traits'.
        Self::truncate(self, len);
    }
    fn synthetic(&mut self, len: usize) {
        self.extend(std::iter::repeat_n(None, len));
    }
}

/// Text a parser produced, with its [`Trace`].
#[derive(Default)]
pub struct Traced<O> {
    pub(crate) text: String,
    pub(crate) origin: O,
}

impl<O: Trace> Traced<O> {
    pub(super) fn push_from(&mut self, text: &str, origin: &O, range: std::ops::Range<usize>) {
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
