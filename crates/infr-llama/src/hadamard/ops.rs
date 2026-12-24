//! The transform's ops in a graph: [`HadamardOps`].

use super::GdnPerm;
use infr_core::graph::{Graph, Op};
use infr_core::tensor::TensorId;

/// One graph's handles for the transform: the scaled sign vectors (weights), and the scratch
/// activation a forward transform writes.
#[derive(Clone, Debug)]
pub struct HadamardOps {
    pub block: usize,
    /// The scaled sign vector per input width, in
    /// [`PrismHadamard::widths`](super::PrismHadamard::widths) order.
    pub signs: Vec<(usize, TensorId)>,
    /// [`PrismHadamard::latent_embd`](super::PrismHadamard::latent_embd): the prologue inverts the
    /// looked-up rows.
    pub latent_embd: bool,
    /// [`PrismHadamard::head`](super::PrismHadamard::head): the output head reads a transformed
    /// input.
    pub head: bool,
    /// Holds a forward transform's result.
    pub out: TensorId,
}

impl HadamardOps {
    fn signs(&self, width: usize) -> TensorId {
        self.signs
            .iter()
            .find(|&&(w, _)| w == width)
            .unwrap_or_else(|| panic!("prism.hadamard declared no sign vector for width {width}"))
            .1
    }

    /// The one op of a transform of `rows` rows of `width` from `x` into `dst`.
    fn push(
        &self,
        g: &mut Graph,
        x: TensorId,
        dst: TensorId,
        rows: usize,
        width: usize,
        inverse: bool,
    ) {
        g.push(Op::Hadamard {
            x,
            signs: self.signs(width),
            dst,
            rows: rows as u32,
            n: width as u32,
            block: self.block as u32,
            inverse,
        });
    }

    /// The transformed input `H·(D·x)` of a folded weight reading `rows` rows of `width`, in
    /// [`Self::out`], which it returns.
    pub(crate) fn forward(
        &self,
        g: &mut Graph,
        x: TensorId,
        rows: usize,
        width: usize,
    ) -> TensorId {
        self.push(g, x, self.out, rows, width, false);
        self.out
    }

    /// [`Self::forward`] of `x` with its value heads first moved from tiled to grouped order
    /// (`prism.hadamard.gdn_v_grouped`, see [`GdnPerm`]).
    pub(crate) fn forward_grouped(
        &self,
        g: &mut Graph,
        x: TensorId,
        rows: usize,
        width: usize,
        perm: GdnPerm,
    ) -> TensorId {
        let GdnPerm { hd, nk, rep } = perm;
        for k in 0..nk {
            for r in 0..rep {
                g.push(Op::CopyStrided {
                    src: x,
                    src_off: ((r * nk + k) * hd) as u32,
                    src_stride: width as u32,
                    dst: self.out,
                    dst_off: ((k * rep + r) * hd) as u32,
                    dst_stride: width as u32,
                    rows: rows as u32,
                    n: hd as u32,
                });
            }
        }
        self.forward(g, self.out, rows, width)
    }

    /// The inverse `D·(H·x)` of `rows` latent rows of `width`, into `dst` (which may be `x`).
    pub(crate) fn inverse(
        &self,
        g: &mut Graph,
        x: TensorId,
        dst: TensorId,
        rows: usize,
        width: usize,
    ) {
        self.push(g, x, dst, rows, width, true);
    }
}
