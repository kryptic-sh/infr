//! An emulated int8 Linear computed as its GPU kernels compute it: the exact integer dot of each
//! 32-element block from the quantizer's codes and the weight's, the block term in the form the
//! driver computes, the minimum taken against the stored block sum, over the kernel's lanes and
//! tree ([`int8_dot_in_form`]). The evaluators are `infr_core::emulate::order`'s, which the
//! per-kernel tests hold the GPU to bit for bit.

use super::{ActEmu, Emulation, LinearEmu, SumOrder};
use crate::pool::SpinPool;
use infr_core::emulate::order::{
    block_terms_into, decode, int8_dot_in_form, BlockSum, Form, Lanes, ReduceOrder,
};
use infr_core::emulate::{quantize_summing, Quantized, BLOCK};
use infr_core::precision::{
    Int8Block, Int8Quant, Int8Variant, MinSum, OpEntry, OpRole, Part, Phase, ScaleType,
};
use infr_core::DType;

/// Whether `form` is one of a block with a scale per half.
fn two_scales(form: Form) -> bool {
    match form {
        Form::Halves { .. } | Form::EachAdded { .. } | Form::FmaHalves { .. } => true,
        Form::Written
        | Form::WrittenDotFused
        | Form::WrittenMinFused
        | Form::MinAfter
        | Form::MinAfterDotFused
        | Form::MinAfterMinFused
        | Form::MinAfterBothFused
        | Form::WrittenDotFirst
        | Form::MinAfterDotFirst
        | Form::FmaMin { .. } => false,
    }
}

/// One int8 Linear's arithmetic: its kernels' declared order and the quantizer ahead of them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Int8Arm {
    lanes: Lanes,
    form: Form,
    block_sum: BlockSum,
    quant: Int8Quant,
    min: MinSum,
}

impl Int8Arm {
    /// The arm of a Linear emulated as `linear` whose kernels declared `order`, or why they do not
    /// go together: the modelled kernels read the plain quantizer's f16 scales and sums.
    pub(super) fn new(order: ReduceOrder, linear: LinearEmu) -> Result<Int8Arm, String> {
        let ReduceOrder::Int8Lanes {
            order,
            form,
            block_sum,
        } = order;
        let ActEmu::Int8(quant) = linear.act else {
            return Err(format!(
                "an int8 order declared beside activations {:?}",
                linear.act
            ));
        };
        if (quant.block, quant.variant, quant.scale)
            != (Int8Block::B32, Int8Variant::Plain, ScaleType::F16)
        {
            return Err(format!("an int8 order over the {quant:?} quantizer"));
        }
        Ok(Int8Arm {
            lanes: order.lanes,
            form,
            block_sum,
            quant,
            min: linear.min,
        })
    }

    /// The Linear of `m` activation rows `x` and the `out_f` weight rows `weight` (format `dt`,
    /// `in_f` inputs, `bpr` bytes a row) into `out`, `m` rows of `out_f`: the rows quantized and
    /// the outputs computed in parallel on `pool`.
    pub(crate) fn linear(
        &self,
        pool: &SpinPool,
        dt: DType,
        (weight, bpr): (&[u8], usize),
        x: &[f32],
        (m, in_f, out_f): (usize, usize, usize),
        out: &mut [f32],
    ) -> Result<(), String> {
        let modelled = matches!(
            dt,
            DType::Q4_0
                | DType::Q5_0
                | DType::Q8_0
                | DType::Q4K
                | DType::Q6K
                | DType::Q2_0
                | DType::Pq2_0
        );
        if !modelled || !in_f.is_multiple_of(BLOCK) {
            return Err(format!(
                "an int8 order over a {dt:?} weight of {in_f} inputs, which no block decode reads"
            ));
        }
        // A two-scale form on a format of one scale would drop its minimum, and a one-scale
        // form on Q6_K its second scale.
        if two_scales(self.form) != (dt == DType::Q6K) {
            return Err(format!(
                "an int8 order in the form {:?} over a {dt:?} weight, whose blocks it does not fit",
                self.form
            ));
        }
        // A format with no minimum has no minimum term.
        let min = (dt == DType::Q4K).then_some(self.min);
        if min.is_some_and(|min| min != MinSum::Stored) {
            return Err(format!(
                "an int8 order over a weight minimum taken as {:?}",
                self.min
            ));
        }
        let rows: Vec<Quantized> = pool
            .collect(m, &|r| {
                quantize_summing(self.quant, &x[r * in_f..(r + 1) * in_f], self.block_sum)
                    .map_err(|e| e.to_string())
            })
            .into_iter()
            .collect::<Result<_, _>>()?;
        // Output-major, so each task owns one weight row's `m` outputs.
        let mut by_output = vec![0.0f32; out_f * m];
        pool.for_chunks_mut(&mut by_output, m, 8, &|o, chunk| {
            let blocks = decode(dt, &weight[o * bpr..(o + 1) * bpr]);
            let mut terms = Vec::with_capacity(blocks.len());
            for (dst, q) in chunk.iter_mut().zip(&rows) {
                block_terms_into(q, &blocks, min, &mut terms)
                    .expect("a plain block quantizer stores the sum a minimum reads");
                *dst = int8_dot_in_form(self.lanes, self.form, &terms);
            }
        });
        pool.for_chunks_mut(out, out_f, 1, &|r, orow| {
            for (o, dst) in orow.iter_mut().enumerate() {
                *dst = by_output[o * m + r];
            }
        });
        Ok(())
    }
}

impl Emulation {
    /// The int8 kernels' arithmetic the dense Linear at `index` of `graph`, in its forward
    /// numbered `forward` in `phase`, computes, `linear` being how [`Self::linear`] emulates it.
    /// `None` for a Linear whose kernels did not all declare one order, and in every
    /// [`SumOrder`] but the default: those reorder the f32 dot of the decoded activations,
    /// which is what the shadow gate's order floor takes the spread of.
    pub(crate) fn int8_arm(
        &self,
        phase: Phase,
        graph: u64,
        forward: u32,
        index: u32,
        linear: LinearEmu,
    ) -> Result<Option<Int8Arm>, String> {
        if self.sum_order != SumOrder::Forward {
            return Ok(None);
        }
        let order = match &self.uniform {
            Some(_) => self.uniform_order,
            None => self
                .entry_key((phase, graph, index), forward)
                .and_then(|key| self.computed.get(&key).copied()),
        };
        order.map(|order| Int8Arm::new(order, linear)).transpose()
    }
}

/// The order a dense Linear's arithmetic was declared to run in: `None` unless every kernel that
/// declared a precision for it declared an order, and all the same one. An op split between
/// kernels that sum differently says nothing about which rows took which, and lone routers,
/// routed experts and their router are computed by other arms.
pub(super) fn declared_by_all(op: &OpEntry) -> Option<ReduceOrder> {
    if op.name != "Linear" || op.role != OpRole::Linear {
        return None;
    }
    let &(_, order, _) = op.orders.first()?;
    let every_kernel_declared = op.math.iter().all(|&(part, _, kernel)| {
        part == Part::Whole && op.orders.iter().any(|&(p, _, k)| p == part && k == kernel)
    });
    (every_kernel_declared && op.orders.iter().all(|&(_, o, _)| o == order)).then_some(order)
}

#[cfg(test)]
#[path = "int8_arm_tests.rs"]
mod tests;
