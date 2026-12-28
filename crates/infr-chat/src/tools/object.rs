//! JSON objects as a reply holds them: where one ends, by its braces counted outside its
//! strings.

/// Whether `c` may stand between an object and one that follows it: whitespace, as everywhere
/// before a reply's first real character, or punctuation, a closer too many among it.
pub fn is_separator(c: char) -> bool {
    c.is_whitespace() || matches!(c, ';' | ',' | '}' | ']')
}

/// Brace tracking for one object, outside strings, a byte at a time.
///
/// A `'` where a key or a value can start quotes a string in a way JSON does not, so where it ends
/// is not told: the object never closes.
#[derive(Default)]
pub struct ObjectScan {
    depth: usize,
    pub in_str: bool,
    esc: bool,
    /// The string it is in has no end.
    unending: bool,
    /// The last byte outside strings that is no whitespace.
    last: u8,
    /// A `'` is as any other byte.
    json_only: bool,
}

impl ObjectScan {
    /// The state just after an object's opening `{`.
    pub fn opened() -> Self {
        Self {
            depth: 1,
            last: b'{',
            ..Self::default()
        }
    }

    /// [`ObjectScan::opened`] for an object that is read as JSON alone.
    pub fn opened_json() -> Self {
        Self {
            json_only: true,
            ..Self::opened()
        }
    }

    /// Take the next byte of the object; `true` when it is the brace that closes it. A reader of
    /// strings alone may feed on past that.
    pub fn feed(&mut self, b: u8) -> bool {
        if self.in_str {
            match b {
                _ if self.unending => {}
                _ if self.esc => self.esc = false,
                b'\\' => self.esc = true,
                b'"' => self.in_str = false,
                _ => {}
            }
            return false;
        }
        let single =
            b == b'\'' && !self.json_only && matches!(self.last, b'{' | b'[' | b',' | b':');
        if !b.is_ascii_whitespace() {
            self.last = b;
        }
        match b {
            b'"' => self.in_str = true,
            _ if single => (self.in_str, self.unending) = (true, true),
            b'{' => self.depth += 1,
            b'}' => {
                self.depth = self.depth.saturating_sub(1);
                return self.depth == 0;
            }
            _ => {}
        }
        false
    }
}

/// Just past the object whose `{` is at `at` and every object that follows it with only
/// [`is_separator`] characters between, `None` when one of them never closes.
pub fn objects_end(text: &str, mut at: usize) -> Option<usize> {
    loop {
        let mut scan = ObjectScan::opened();
        let closer = text.as_bytes()[at + 1..]
            .iter()
            .position(|&b| scan.feed(b))?;
        let end = at + 1 + closer + 1;
        let rest = text[end..].trim_start_matches(is_separator);
        if !rest.starts_with('{') {
            return Some(end);
        }
        at = text.len() - rest.len();
    }
}

/// Where the reading of `text`'s blocks starts: past the objects it opens with, and whether one
/// of them never closes, which leaves nothing to read.
pub fn reading_start(text: &str) -> (usize, bool) {
    let rest = text.trim_start();
    if !rest.starts_with('{') {
        return (0, false);
    }
    match objects_end(text, text.len() - rest.len()) {
        Some(end) => (end, false),
        None => (text.len(), true),
    }
}
