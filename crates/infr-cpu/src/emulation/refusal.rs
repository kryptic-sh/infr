//! Why a GPU run cannot be emulated.

use infr_core::precision::{Part, Phase};

/// Why [`Emulation::from_report`](super::Emulation::from_report) refuses a GPU run.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// Ops with a precision conflict in the run (kernels declaring more than one precision for one
    /// part in one forward, or a router precision contract violation), which one table cannot
    /// reproduce: `(phase, graph, index, part)`.
    Conflicted(Vec<(Phase, u64, u32, Part)>),
    /// The run's report holds this many dispatches whose declared precision disagrees with what
    /// wrote their inputs: its declarations cannot be trusted.
    Inconsistent(usize),
    /// Ops the run ran a kernel for that carried no precision.
    Untagged(Vec<String>),
    /// An op whose declared precision this emulation does not reproduce.
    Unsupported {
        phase: Phase,
        graph: u64,
        index: u32,
        why: String,
    },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::Conflicted(ops) => write!(
                f,
                "{} conflicted ops in one forward (multiple precisions or a router precision \
                 violation), first {:?}",
                ops.len(),
                ops.first()
            ),
            Refusal::Inconsistent(n) => {
                write!(f, "{n} dispatches disagree with what wrote their inputs")
            }
            Refusal::Untagged(ops) => write!(f, "ops ran untagged kernels: {ops:?}"),
            Refusal::Unsupported {
                phase,
                graph,
                index,
                why,
            } => write!(f, "{phase:?} op {index}@{graph:016x}: {why}"),
        }
    }
}

impl std::error::Error for Refusal {}
