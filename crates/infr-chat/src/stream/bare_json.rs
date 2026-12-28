//! The objects that follow the one a content region opens with.

use super::BareJson;
use crate::tools::{ObjectScan, is_separator};

/// How far the objects after a region's first have been read.
#[derive(Default)]
pub(super) struct Following {
    /// The next byte to read, and just past the last object that closed; both zero until the
    /// first is looked for.
    scanned: usize,
    end: usize,
    object: Option<ObjectScan>,
    /// Something else came: no further object follows.
    over: bool,
}

impl BareJson {
    /// [`crate::tools::reading_start`] as the region arrives: just past its first object, which
    /// has closed, and those that follow it, `None` while one of them is open.
    pub(super) fn past_objects(&mut self, raw: &str) -> Option<usize> {
        let first = self.end?;
        let next = &mut self.following;
        if next.end == 0 {
            (next.scanned, next.end) = (first, first);
        }
        while !next.over && next.scanned < raw.len() {
            let Some(c) = raw[next.scanned..].chars().next() else {
                break;
            };
            // A character's first byte says all a brace scan needs of it.
            let b = raw.as_bytes()[next.scanned];
            next.scanned += c.len_utf8();
            match &mut next.object {
                Some(scan) => {
                    if scan.feed(b) {
                        next.object = None;
                        next.end = next.scanned;
                    }
                }
                None if b == b'{' => next.object = Some(ObjectScan::opened()),
                None => next.over = !is_separator(c),
            }
        }
        next.object.is_none().then_some(next.end)
    }
}
