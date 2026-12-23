//! Plan 23's emulated reference: which roundings the CPU's reference mode applies, op by op, so
//! that it computes what a GPU run declared it computed (`infr_core::precision`), built from that
//! run's precision report ([`Emulation::from_report`]). The roundings themselves are
//! `infr_core::emulate`'s; [`CpuBackend::reference_emulating`](crate::CpuBackend::reference_emulating)
//! applies them.
//!
//! Emulated today: a Linear's activations (rounded to f16 or bf16, or through the GPU's int8
//! quantizer, decoded as its consumers read it) and its weights (rounded to the f16 or bf16
//! operand a kernel stages them as), for dense Linears, a routed-expert FFN's router and expert
//! parts and a lone router; a min-carrying weight's term against the quantizer's stored block
//! sum ([`MinSum::Stored`], added by the Linear and MoE arms); and the rounding of a KV store's
//! source; and an attention op's Q, K and V (rounded to f16 where the kernel reads them so), its
//! scores, its probabilities and its online softmax ([`AttnEmu`]). A dense int8 Linear whose
//! kernels all declared one order ([`ReduceOrder`]) computes its sum in that order, from the
//! quantizer's codes and the weight's, in the default [`SumOrder`] only.

mod fingerprint;
mod int8_arm;
mod linear;
mod lookup;
mod profile;
mod refusal;
mod report;
mod sum_order;

pub use crate::attn_emu::AttnEmu;
use crate::linear_tap::ActSim;
pub(crate) use linear::{add_min_term, corr_rows};
pub use linear::{decode_int8, ActEmu, LinearEmu};
pub use profile::DataTypeProfile;
pub use refusal::Refusal;
pub use sum_order::SumOrder;

use infr_core::emulate::order::ReduceOrder;
use infr_core::precision::{GraphForwards, MinSum, Part, Phase, Round};
use std::collections::{HashMap, HashSet};

/// Every [`Part`], for a table that sets each.
const PARTS: [Part; 4] = [
    Part::Whole,
    Part::Router,
    Part::ExpertsGateUp,
    Part::ExpertsDown,
];

/// A new [`Part`] stops this compiling until it is added to [`PARTS`].
const _: () = match Part::Whole {
    Part::Whole | Part::Router | Part::ExpertsGateUp | Part::ExpertsDown => {}
};

/// One op of one phase: `(phase, graph id, op index)`.
type OpKey = (Phase, u64, u32);

/// One op of one phase as the table files it: `(phase, graph id, op index, forward)`, the forward
/// `None` for an op every forward of which the report filed alike and `Some` for one it filed
/// forward by forward ([`PhaseMath::forwards`](infr_core::precision::PhaseMath::forwards)).
type EntryKey = (Phase, u64, u32, Option<u32>);

/// The roundings an emulated reference applies, by op.
#[derive(Clone, Debug, Default)]
pub struct Emulation {
    /// The order of every emulated Linear's sum over K: [`Self::with_sum_order`].
    sum_order: SumOrder,
    /// Each Linear's, and each part of a routed-expert FFN's, emulation.
    linears: HashMap<(EntryKey, Part), LinearEmu>,
    /// The orders the GPU's kernels of each op and part were declared to sum in, ascending, for
    /// those that declared one.
    orders: HashMap<(EntryKey, Part), Vec<ReduceOrder>>,
    /// The order each dense Linear the emulation computes as its kernels do is computed in: one
    /// every kernel that did its arithmetic declared ([`int8_arm::declared_by_all`]).
    computed: HashMap<EntryKey, ReduceOrder>,
    /// The order every dense Linear of a uniform table computes in:
    /// [`Self::with_uniform_order`].
    uniform_order: Option<ReduceOrder>,
    /// Each KV store's source rounding.
    kv_source: HashMap<EntryKey, Round>,
    /// Every op the report filed.
    known: HashSet<OpKey>,
    /// The forwards, ascending, that filed each op the report filed forward by forward.
    by_forward: HashMap<OpKey, Vec<u32>>,
    /// The forwards the GPU run executed of each graph whose ops the report filed, by phase and
    /// graph: what the emulated run's own forwards are held to.
    graph_forwards: HashMap<(Phase, u64), GraphForwards>,
    /// One emulation for every Linear (by part) and KV store, ahead of the maps:
    /// [`Self::uniform_by_part`].
    uniform: Option<(HashMap<Part, LinearEmu>, Round)>,
    /// Each attention op's emulation.
    attention: HashMap<EntryKey, AttnEmu>,
    /// The emulation of every attention op, ahead of the map: [`Self::with_attention`].
    uniform_attention: Option<AttnEmu>,
}

impl Emulation {
    /// The production CPU's own int8 activations as an emulation: every quantized-weight Linear
    /// (and every part of a routed-expert FFN) takes the activation quantizer the production
    /// backend feeds that weight's format ([`ActSim::CPU_Q8`], [`ActSim::CPU_Q8_32`]), float weights
    /// stay as they are, and nothing else is rounded. The reference this builds computes what
    /// production does up to the order of each dot's sum (plan 23 S4); the CPU backend files no
    /// precision report of its own, so this table is where its int8 path declares itself.
    pub fn cpu_production_int8() -> Emulation {
        Self::uniform(
            LinearEmu {
                act: ActEmu::Candidate {
                    q8: ActSim::CPU_Q8,
                    q8_32: ActSim::CPU_Q8_32,
                },
                weight: Round::None,
                min: MinSum::None,
            },
            Round::None,
        )
    }

    /// Canonical, device-independent emulation table for a Plan 23 data-type profile
    /// ([`DataTypeProfile`]).
    pub fn for_profile(profile: DataTypeProfile) -> Emulation {
        profile.emulation()
    }

    /// One emulation for every Linear (and every part of every routed-expert FFN) and one source
    /// rounding for every KV store, whatever graph or phase they are in.
    pub fn uniform(linear: LinearEmu, kv_source: Round) -> Emulation {
        Self::uniform_by_part(|_| linear, kv_source)
    }

    /// [`Self::uniform`] with each part's emulation `linear(part)`: a dense Linear is
    /// [`Part::Whole`], and a lone router (`Op::MoeRoute`) takes [`Part::Router`] like a
    /// routed-expert FFN's router.
    pub fn uniform_by_part(linear: impl Fn(Part) -> LinearEmu, kv_source: Round) -> Emulation {
        Emulation {
            uniform: Some((PARTS.iter().map(|&p| (p, linear(p))).collect(), kv_source)),
            ..Emulation::default()
        }
    }

    /// This table with every emulated Linear's dot summed in `order` ([`SumOrder`]).
    pub fn with_sum_order(self, order: SumOrder) -> Emulation {
        Emulation {
            sum_order: order,
            ..self
        }
    }

    /// A uniform table with every dense Linear computed in `order`, as a table made from a
    /// report computes those whose kernels declared one: each must then take int8 activations
    /// over a weight the int8 arm reads, or its execution is refused.
    pub fn with_uniform_order(self, order: ReduceOrder) -> Emulation {
        Emulation {
            uniform_order: Some(order),
            ..self
        }
    }

    /// Whether any Linear is computed in a declared order, in the default [`SumOrder`].
    pub fn computes_declared_orders(&self) -> bool {
        !self.computed.is_empty() || self.uniform_order.is_some()
    }

    /// This table with every Linear on the f32 dot of its decoded activations, whatever order
    /// was declared: what the shadow gate's order floor takes its sum orders over. Its
    /// fingerprint differs from that of the table it came from wherever that one computed in an
    /// order.
    pub fn without_declared_orders(mut self) -> Emulation {
        self.computed.clear();
        self.uniform_order = None;
        self
    }

    /// The order the emulated Linears sum in.
    pub fn sum_order(&self) -> SumOrder {
        self.sum_order
    }

    /// [`Self::uniform`] and the like, with `attention` emulating every attention op.
    pub fn with_attention(self, attention: AttnEmu) -> Emulation {
        Emulation {
            uniform_attention: Some(attention),
            ..self
        }
    }
}

#[cfg(test)]
#[path = "emulation/emulation_tests.rs"]
mod tests;
