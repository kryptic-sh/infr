//! The attention kernels' shapes and their host evaluators of Q·K and a block's row sum.

use super::{adjacent_tree, halving_tree};

/// How a kernel takes Q·K.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkOrder {
    /// One accumulator over the elements in order (`attn_kv`, `attn_nc_fa`, `attn.comp`).
    Sequential,
    /// 32 lanes, lane `l` holding the vec4s `l, l + 32, ..` of the row, each summed as a GLSL
    /// `dot` and added in turn, then the lanes by a subgroup add (`attn_partial`,
    /// `attn_partial_mrows_c256`).
    Lanes32,
    /// 16 lanes, lane `l` holding the vec4s `l, l + 16, ..` of the row, each summed as a GLSL
    /// `dot` and added in turn, then the 16 lanes by a subgroup add
    /// (`attn_partial_mrows_c256_sg16`).
    Lanes16,
    /// A cooperative-matrix tile with f16 operands (the flash kernels).
    Coopmat,
}

/// How a kernel sums one block's probabilities into the row's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSum {
    /// In key order (`attn.comp`, `mla_sg`).
    Sequential,
    /// 64 threads, thread `t` taking keys `t, t + 64, ..`, then a halving tree (`attn_kv`,
    /// `attn_partial`, `attn_partial_mrows_c256`, `attn_partial_mrows_c256_sg16`).
    Halving64,
    /// 4 lanes of 16 consecutive keys each, then a clustered add (the flash kernels).
    Cluster4x16,
    /// 8 threads of 8 consecutive keys each, then the 8 in order (`attn_nc_fa`).
    Threads8x8,
}

/// How a kernel accumulates P·V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PvOrder {
    /// A block's terms summed in key order, then `acc = acc·corr + part` (`attn_kv`,
    /// `attn_nc_fa`, `mla_sg`).
    BlockSequential,
    /// As `BlockSequential`, with the keys split across `n` subgroups by `j % n` and the subgroup
    /// partials added in subgroup order `((p_0 + p_1) + ...)` (`attn_partial` at a head dim of 128
    /// or under and `attn_partial_mrows_c256` with `n = 2`; `attn_partial_mrows_c256_sg16` with
    /// `n = 4`).
    BlockSubgroups(usize),
    /// `acc = acc·corr`, then each term added to it in key order (`attn.comp`).
    Running,
    /// The cooperative-matrix accumulator: `acc = acc·corr`, then the f16 P and V pairs of
    /// consecutive keys accumulated by the matrix unit (the flash kernels).
    Coopmat,
}

/// How a kernel merges its split-K partials.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// One partial.
    None,
    /// `attn_combine.comp`: `l = Σ l_c·w_c`, `acc = Σ acc_c·w_c` in chunk order, `acc·(1/l)`.
    Chunks,
    /// `attn_flash_combine.comp`: the same sums, then `acc / l`.
    Flash,
}

/// A kernel's normalisation of a single partial.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    MulInv,
    Div,
}

/// The shape of a kernel's attention, which sets its floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnOrder {
    pub qk: QkOrder,
    /// Keys per online block (a whole split or chunk for a two-pass kernel).
    pub tile: usize,
    /// Keys per split-K partial, from the first key.
    pub split: Option<usize>,
    pub rowsum: RowSum,
    pub pv: PvOrder,
    pub combine: Combine,
    pub norm: Norm,
}

/// Subgroup-lane Q·K dot over `width` lanes: lane `l` sums its strided vec4 `dot`s in turn, then
/// `adjacent_tree` reduces across the `width` lanes.
pub fn qk_lanes(q: &[f32], k: &[f32], width: usize) -> f32 {
    let vecs = q.len() / 4;
    let lanes: Vec<f32> = (0..width)
        .map(|lane| {
            (lane..vecs).step_by(width).fold(0.0f32, |acc, v| {
                let (a, b) = (&q[4 * v..4 * v + 4], &k[4 * v..4 * v + 4]);
                acc + (((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3])
            })
        })
        .collect();
    adjacent_tree(lanes)
}

/// The f32 sum of a block's probabilities `p` in `order`.
pub fn row_sum(order: RowSum, p: &[f32]) -> f32 {
    let seq = |xs: &[f32]| xs.iter().fold(0.0f32, |a, &x| a + x);
    match order {
        RowSum::Sequential => seq(p),
        RowSum::Halving64 => halving_tree(
            (0..64)
                .map(|t| p.iter().skip(t).step_by(64).fold(0.0f32, |a, &x| a + x))
                .collect(),
        ),
        RowSum::Cluster4x16 => {
            let mut lanes = [0.0f32; 4];
            for (c, lane) in lanes.iter_mut().enumerate() {
                *lane = seq(p.get(c * 16..((c + 1) * 16).min(p.len())).unwrap_or(&[]));
            }
            adjacent_tree(lanes.to_vec())
        }
        RowSum::Threads8x8 => {
            let parts: Vec<f32> = (0..8)
                .map(|t| seq(p.get(t * 8..((t + 1) * 8).min(p.len())).unwrap_or(&[])))
                .collect();
            seq(&parts)
        }
    }
}
