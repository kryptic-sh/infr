//! The emulated reference's runs for one GPU run: the summation orders the order floor takes the
//! spread of, and the run the GPU is scored against.
//!
//! The floor's orders are the f32 dot's, whatever the GPU declared. The scored reference is the
//! first of them ([`SumOrder::Forward`]), unless the table computes Linears in an order the GPU
//! declared: then it is a run of its own that does, outside the floor, so a pair of the floor
//! never spans the distance between the kernel's arithmetic and the f32 dot.

use super::oracle::{Emulated, Oracle, Query};
use crate::seam::{ForcedLogits, GraphShape};
use anyhow::Result;
use infr_cpu::emulation::{Emulation, SumOrder};
use std::sync::Arc;

/// The runs [`run`] made.
pub(super) struct EmulatedRuns {
    /// The floor's runs by order, [`SumOrder::Forward`] first: every order where a floor is
    /// taken, `Forward` alone where none is.
    pub(super) floor: Vec<(SumOrder, ForcedLogits)>,
    /// The run computing in the declared orders, for a table that computes in any.
    computed: Option<ForcedLogits>,
}

impl EmulatedRuns {
    /// The run the GPU run is scored against, and the f32 reference's offset is taken to.
    pub(super) fn reference(&self) -> &ForcedLogits {
        match &self.computed {
            Some(run) => run,
            None => &self.floor[0].1,
        }
    }

    /// The f32 `Forward` run, where the scored reference is another one: the reference the
    /// offset would be taken to had no order been declared, which the log sets beside it.
    pub(super) fn f32_forward_beside_computed(&self) -> Option<&ForcedLogits> {
        self.computed.as_ref().map(|_| &self.floor[0].1)
    }
}

/// The table of the run a GPU run whose report gave `emulation` is scored against
/// (`EmulatedRuns::reference`): in the declared orders where it computes in any, and otherwise
/// in none, the f32 dot in [`SumOrder::Forward`] either way.
pub fn scored_emulation(emulation: Emulation) -> Emulation {
    let declared = match emulation.computes_declared_orders() {
        true => emulation,
        false => emulation.without_declared_orders(),
    };
    declared.with_sum_order(SumOrder::Forward)
}

/// Run `emulation` along `q` at `shape`: where it computes in a declared order, that run first,
/// then the floor's orders (all of them where `floored`, else `Forward` alone).
///
/// The scored reference goes first because [`Oracle::run_emulated`] recomputes only the first
/// entry it serves from the cache, its canary.
pub(super) fn run(
    oracle: &Oracle,
    q: &Query,
    shape: GraphShape,
    emulation: Emulation,
    floored: bool,
) -> Result<EmulatedRuns> {
    let run = |emulation: Emulation| {
        oracle.run_emulated(
            q,
            &Emulated {
                emulation: Arc::new(emulation),
                shape,
            },
        )
    };
    let plain = emulation.clone().without_declared_orders();
    let computed = emulation
        .computes_declared_orders()
        .then(|| run(scored_emulation(emulation)))
        .transpose()?;
    let orders = if floored {
        &SumOrder::ALL[..]
    } else {
        &SumOrder::ALL[..1]
    };
    let floor = orders
        .iter()
        .map(|&order| Ok((order, run(plain.clone().with_sum_order(order))?)))
        .collect::<Result<_>>()?;
    Ok(EmulatedRuns { floor, computed })
}
