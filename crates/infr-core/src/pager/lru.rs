//! A [`Pager`](super::Pager)'s recency order: an intrusive doubly linked list over node indices,
//! coldest first.
//!
//! A node is a slot, or a block group whose [`Pager::touch_group`](super::Pager::touch_group) is
//! in force (see `groups`). Node `0` is the sentinel: its `next` is the cold end and its `prev`
//! the hot end, so pushing at either end, moving a node and unlinking one are a few index writes
//! with no allocation. A node that is in no list links to itself.
//!
//! ## Segments (SLRU)
//! The list is split in two contiguous segments: probation (cold side) and protected (hot side,
//! from [`Lru::boundary`] to the hot end). A miss enters at the hot end of probation
//! ([`Lru::push_probation`]); a reuse is promoted to the hot end of protected ([`Lru::push_hot`]).
//! When protected holds more than its cap, its coldest node simply becomes the hottest node of
//! probation, which in one list is moving the boundary one node hotter. Victims are still taken
//! from the cold end, so probation is drained first: a block used once cannot push out the blocks
//! used again. With a cap of 0 (the default) protected is always empty, every insertion lands at
//! the hot end, and the order is exactly plain LRU. The cap counts nodes, so a group node counts
//! as one.

/// The sentinel, and what [`Lru::hotter`] returns past the hot end.
pub(super) const END: u32 = 0;

#[derive(Debug, Clone, Copy)]
struct Link {
    prev: u32,
    next: u32,
}

/// What a node index stands for.
pub(super) enum Node {
    Slot(u32),
    Group(usize),
}

#[derive(Debug)]
pub(super) struct Lru {
    links: Vec<Link>,
    n_slots: u32,
    /// Per node: whether it is in the protected segment.
    protected: Vec<bool>,
    /// The coldest protected node, or [`END`] when protected is empty.
    boundary: u32,
    n_protected: usize,
    protected_cap: usize,
}

impl Lru {
    /// An empty order over `n_slots` slot nodes, and no group nodes yet.
    pub(super) fn new(n_slots: usize) -> Self {
        let n_slots = u32::try_from(n_slots).expect("pager: n_slots must fit a u32 slot index");
        Self {
            links: (0..=n_slots).map(|n| Link { prev: n, next: n }).collect(),
            n_slots,
            protected: vec![false; n_slots as usize + 1],
            boundary: END,
            n_protected: 0,
            protected_cap: 0,
        }
    }

    /// The most nodes the protected segment holds. 0 is plain LRU.
    pub(super) fn set_protected_cap(&mut self, cap: usize) {
        self.protected_cap = cap;
        self.trim_protected();
    }

    /// The node of slot `s`.
    pub(super) fn slot(s: u32) -> u32 {
        s + 1
    }

    /// The node of group `g`. [`Self::grow_groups`] must have made room for it.
    pub(super) fn group(&self, g: usize) -> u32 {
        self.n_slots + 1 + u32::try_from(g).expect("pager: group index fits a u32")
    }

    pub(super) fn node(&self, n: u32) -> Node {
        if n <= self.n_slots {
            Node::Slot(n - 1)
        } else {
            Node::Group((n - self.n_slots - 1) as usize)
        }
    }

    /// Make room for nodes of groups `0..n_groups`.
    pub(super) fn grow_groups(&mut self, n_groups: usize) {
        let want = self.n_slots as usize + 1 + n_groups;
        while self.links.len() < want {
            let n = u32::try_from(self.links.len()).expect("pager: node index fits a u32");
            self.links.push(Link { prev: n, next: n });
            self.protected.push(false);
        }
    }

    /// The coldest node, or [`END`] when the list is empty.
    pub(super) fn coldest(&self) -> u32 {
        self.links[END as usize].next
    }

    /// The node after `n` towards the hot end, or [`END`].
    pub(super) fn hotter(&self, n: u32) -> u32 {
        self.links[n as usize].next
    }

    pub(super) fn is_linked(&self, n: u32) -> bool {
        self.links[n as usize].next != n
    }

    pub(super) fn unlink(&mut self, n: u32) {
        if self.protected[n as usize] {
            if self.boundary == n {
                self.boundary = self.hotter(n);
            }
            self.protected[n as usize] = false;
            self.n_protected -= 1;
        }
        let Link { prev, next } = self.links[n as usize];
        self.links[prev as usize].next = next;
        self.links[next as usize].prev = prev;
        self.links[n as usize] = Link { prev: n, next: n };
    }

    fn link_before(&mut self, n: u32, at: u32) {
        debug_assert!(!self.is_linked(n), "pager: node {n} is linked twice");
        let prev = self.links[at as usize].prev;
        self.links[n as usize] = Link { prev, next: at };
        self.links[prev as usize].next = n;
        self.links[at as usize].prev = n;
    }

    /// Link `n`, which must be in no list, just colder than `at` (or at the hot end, for [`END`]).
    /// It joins the segment of the position it lands in, so the segments stay contiguous.
    pub(super) fn insert_before(&mut self, n: u32, at: u32) {
        let joins_protected = if at == END {
            self.boundary != END
        } else {
            self.protected[at as usize]
        };
        self.link_before(n, at);
        if joins_protected {
            if at == self.boundary {
                self.boundary = n;
            }
            self.protected[n as usize] = true;
            self.n_protected += 1;
            self.trim_protected();
        }
    }

    /// Link `n` at the hot end of protected: a reuse.
    pub(super) fn push_hot(&mut self, n: u32) {
        self.link_before(n, END);
        if self.boundary == END {
            self.boundary = n;
        }
        self.protected[n as usize] = true;
        self.n_protected += 1;
        self.trim_protected();
    }

    /// Link `n` at the hot end of probation: a first use.
    pub(super) fn push_probation(&mut self, n: u32) {
        self.link_before(n, self.boundary);
    }

    /// Link `n` at the cold end, in probation.
    pub(super) fn push_cold(&mut self, n: u32) {
        self.link_before(n, self.coldest());
    }

    /// Hand protected's coldest nodes to probation until it fits its cap.
    fn trim_protected(&mut self) {
        while self.n_protected > self.protected_cap {
            let b = self.boundary;
            self.protected[b as usize] = false;
            self.n_protected -= 1;
            self.boundary = self.hotter(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The list from cold to hot, as node indices.
    fn order(l: &Lru) -> Vec<u32> {
        let mut out = Vec::new();
        let mut n = l.coldest();
        while n != END {
            out.push(n);
            n = l.hotter(n);
        }
        out
    }

    #[test]
    fn without_a_cap_probation_is_the_hot_end() {
        let mut l = Lru::new(3);
        l.push_probation(1);
        l.push_hot(2);
        l.push_probation(3);
        assert_eq!(order(&l), [1, 2, 3]);
        assert_eq!((l.boundary, l.n_protected), (END, 0));
    }

    #[test]
    fn a_first_use_lands_below_the_reused_blocks() {
        let mut l = Lru::new(4);
        l.set_protected_cap(2);
        l.push_probation(1);
        l.push_hot(2);
        l.push_hot(3);
        l.push_probation(4);
        assert_eq!(order(&l), [1, 4, 2, 3]);
        assert_eq!(l.boundary, 2);
    }

    #[test]
    fn protected_overflow_moves_its_coldest_into_probation() {
        let mut l = Lru::new(4);
        l.set_protected_cap(2);
        l.push_hot(1);
        l.push_hot(2);
        l.push_hot(3);
        assert_eq!(l.boundary, 2);
        assert!(!l.protected[1]);
        l.push_probation(4);
        assert_eq!(order(&l), [1, 4, 2, 3]);
    }

    #[test]
    fn unlinking_the_boundary_moves_it_hotter() {
        let mut l = Lru::new(3);
        l.set_protected_cap(3);
        l.push_hot(1);
        l.push_hot(2);
        l.unlink(1);
        assert_eq!((l.boundary, l.n_protected), (2, 1));
        l.unlink(2);
        assert_eq!((l.boundary, l.n_protected), (END, 0));
    }

    #[test]
    fn insert_before_a_protected_node_joins_protected() {
        let mut l = Lru::new(3);
        l.set_protected_cap(3);
        l.push_hot(1);
        l.insert_before(2, 1);
        assert_eq!(order(&l), [2, 1]);
        assert_eq!((l.boundary, l.n_protected), (2, 2));
        l.push_cold(3);
        assert_eq!(order(&l), [3, 2, 1]);
        assert!(!l.protected[3]);
    }
}
