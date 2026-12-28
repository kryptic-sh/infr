//! The router and per-expert biases of `Op::MoeFfn` and `Op::MoeRoute`.

use std::sync::Arc;

use super::*;
use crate::pool::SpinPool;

/// Adds `bias` (`[n_expert]`) to each row of `logits` (`[rows, n_expert]`), ahead of the gating.
pub(super) fn add_router_bias(logits: &mut [f32], bias: Option<&[f32]>) {
    let Some(bias) = bias else {
        return;
    };
    for row in logits.chunks_mut(bias.len().max(1)) {
        for (l, b) in row.iter_mut().zip(bias) {
            *l += b;
        }
    }
}

/// `expert`'s `width` values of the bias `b`.
fn expert_row(b: &Option<Arc<Vec<f32>>>, expert: usize, width: usize) -> Option<&[f32]> {
    b.as_ref().map(|b| &b[expert * width..(expert + 1) * width])
}

/// The per-expert biases of one `Op::MoeFfn`: gate and up `[n_expert, n_ff_exp]`, down
/// `[n_expert, ne]`, each row one expert's.
pub(super) struct ExpertBiases {
    pub(super) gate: Option<Arc<Vec<f32>>>,
    pub(super) up: Option<Arc<Vec<f32>>>,
    pub(super) down: Option<Arc<Vec<f32>>>,
}

impl ExpertBiases {
    /// One pair's gated activation row for `expert`, [`gated_act_row`] with that expert's gate
    /// and up biases added to the projections.
    pub(super) fn gated_row(
        &self,
        expert: usize,
        act: Activation,
        clamp: Option<infr_core::graph::SwigluClamp>,
        out: &mut [f32],
        gate: impl Fn(usize) -> f32,
        up: impl Fn(usize) -> f32,
    ) {
        if self.gate.is_none() && self.up.is_none() {
            return gated_act_row(act, clamp, out, gate, up);
        }
        let width = out.len();
        let (gb, ub) = (
            expert_row(&self.gate, expert, width),
            expert_row(&self.up, expert, width),
        );
        gated_act_row(
            act,
            clamp,
            out,
            |f| gate(f) + gb.map_or(0.0, |b| b[f]),
            |f| up(f) + ub.map_or(0.0, |b| b[f]),
        );
    }

    /// Adds its expert's down bias to each pair's down projection in `y_pairs` (`ne` a pair).
    pub(super) fn add_down(
        &self,
        pool: &SpinPool,
        pairs: &ExpertPairs,
        y_pairs: &mut [f32],
        ne: usize,
    ) {
        let Some(down) = &self.down else {
            return;
        };
        pool.for_chunks_mut(y_pairs, ne, 1, &|p, row| {
            let expert = pairs.buckets[pairs.pair_bucket[p] as usize].0;
            for (y, b) in row.iter_mut().zip(&down[expert * ne..(expert + 1) * ne]) {
                *y += b;
            }
        });
    }
}

impl CpuBackend {
    /// The bias `id` names, `None` where the op has none, refused unless it holds `len` values.
    pub(super) fn read_bias(
        &self,
        weight: impl Fn(TensorId) -> Result<Arc<Vec<f32>>>,
        id: Option<TensorId>,
        name: &str,
        len: usize,
    ) -> Result<Option<Arc<Vec<f32>>>> {
        let Some(id) = id else {
            return Ok(None);
        };
        let values = weight(id)?;
        if values.len() != len {
            return Err(self.refuse(format!(
                "cpu Op::MoeFfn/MoeRoute: {name} holds {} values, needs {len}",
                values.len()
            )));
        }
        Ok(Some(values))
    }
}

#[cfg(test)]
#[path = "bias_tests.rs"]
mod tests;
