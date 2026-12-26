//! How often each op of a run dispatched each kernel, the ops the report does not classify
//! included, and the dispatches made under no op: what a kernel inventory of a run reads.

use super::serial::Name;
use super::{Phase, PrecisionReport};
use std::collections::BTreeMap;

/// One kernel under one op of a graph.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct DispatchSite {
    /// The op's graph ([`graph_id`](super::graph_id)).
    pub graph: u64,
    /// The op's index in its graph's op list.
    pub index: u32,
    /// The op's kind, as the graph names it.
    #[serde(deserialize_with = "super::serial::names")]
    pub op: Name,
    #[serde(deserialize_with = "super::serial::names")]
    pub kernel: Name,
}

/// How many dispatches were recorded at each site. A forward that replays a recording records
/// nothing, so it adds none.
pub type DispatchCounts = BTreeMap<DispatchSite, u64>;

/// A kernel dispatched outside every op of a phase: with no op open (the decode replay's position
/// advance and sampled-id log, which belong to the forward and not to one of its ops, and the
/// cache-size bandwidth sweep a decode may run inside its forward), or with no phase marked.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub struct UnplacedSite {
    /// The phase: of the forward open around a dispatch with no op, `None` with no forward open
    /// or no phase marked.
    pub phase: Option<Phase>,
    /// The op open with no phase marked; `None` with no op open.
    #[serde(deserialize_with = "super::serial::names")]
    pub op: Option<Name>,
    #[serde(deserialize_with = "super::serial::names")]
    pub kernel: Name,
}

impl PrecisionReport {
    /// Count `n` dispatches at `site`, outside every op of a phase.
    pub fn add_unplaced(&mut self, site: UnplacedSite, n: u64) {
        *self.unplaced.entry(site).or_default() += n;
    }

    /// Count `n` dispatches at `site` in `phase`, under an op [`classify`](super::classify) names
    /// (`classified`) or one it does not.
    pub fn add_dispatches(&mut self, phase: Phase, classified: bool, site: DispatchSite, n: u64) {
        let p = self.phase_mut(phase);
        let counts = if classified {
            &mut p.dispatched
        } else {
            &mut p.unclassified
        };
        *counts.entry(site).or_default() += n;
    }
}

/// Add `other`'s counts to `into`.
pub(super) fn merge_counts(into: &mut DispatchCounts, other: &DispatchCounts) {
    for (&site, &n) in other {
        *into.entry(site).or_default() += n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Merging two runs' reports adds their dispatch counts, classified and unclassified apart.
    #[test]
    fn merging_reports_adds_dispatch_counts() {
        let site = |kernel| DispatchSite {
            graph: 1,
            index: 2,
            op: "RmsNorm",
            kernel,
        };
        let mut a = PrecisionReport::default();
        a.add_dispatches(Phase::Decode, false, site("rmsnorm"), 2);
        a.add_dispatches(Phase::Decode, true, site("native_q4k"), 1);
        let mut b = PrecisionReport::default();
        b.add_dispatches(Phase::Decode, false, site("rmsnorm"), 3);
        b.add_dispatches(Phase::Decode, false, site("rmsnorm_wide"), 1);
        let loose = UnplacedSite {
            phase: Some(Phase::Decode),
            op: None,
            kernel: "params_advance",
        };
        a.add_unplaced(loose, 1);
        b.add_unplaced(loose, 4);
        a.merge(&b);
        assert_eq!(a.unplaced, BTreeMap::from([(loose, 5)]));
        assert_eq!(
            a.decode.unclassified,
            BTreeMap::from([(site("rmsnorm"), 5), (site("rmsnorm_wide"), 1)])
        );
        assert_eq!(
            a.decode.dispatched,
            BTreeMap::from([(site("native_q4k"), 1)])
        );
        assert!(a.prefill.unclassified.is_empty() && a.prefill.dispatched.is_empty());
    }
}
