//! The reduction orders the per-kernel precision harness models, and the host f32 evaluators that
//! sum in them: the lane and halving trees, the coopmat units' accumulates, the int8 kernels'
//! block terms and the attention kernels' shapes.
//!
//! The harness items named in the comments here and in the child modules (tests and helpers such as
//! `measure_reduction_orders`) are in `infr-vulkan`'s test-only `kernel_precision` module.

use super::BLOCK;

mod attention;
pub use attention::{AttnOrder, Combine, Norm, PvOrder, QkOrder, RowSum, qk_lanes, row_sum};
mod coopmat;
pub use coopmat::{
    SPLIT_K_TILE_BK, coopmat_fresh_acc_dot, coopmat_rdna3_dot, coopmat_rdna3_step,
    coopmat_rdna4_dot, coopmat_xe1_dot, coopmat_xe1_step,
};
mod int8;
pub use int8::{
    BlockSum, BlockTerm, Form, HalfFused, Int8Order, Lanes, ReduceOrder, Term, block_terms,
    block_terms_into, int8_dot_in_form, int8_dot_in_order,
};
mod weight_blocks;
pub use weight_blocks::{WBlock, decode, f16_at};

/// The reduction order of a kernel, which sets the floor its RMS is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// One accumulator over the terms in element order (`native_gemm_fma.comp`'s k loop).
    Sequential,
    /// `lanes` threads, each with `vec` accumulators: element `e` is in chunk `e / vec`, which
    /// lane `chunk % lanes` takes, into accumulator `e % vec`; with `split2`, a lane's
    /// alternate chunks go to a second set of accumulators added to the first at the end
    /// (`native_gemv_f32_mo.comp`'s `a0`/`a1`). A lane's accumulators combine as
    /// `(x + y) + (z + w)`, and the lanes by a halving tree (`red[t] += red[t + stride]`).
    LaneTree {
        lanes: usize,
        vec: usize,
        split2: bool,
    },
    /// `native_gemv_sg.comp` at `lanes` lanes: lane `l` takes the 32-element sub-blocks `l,
    /// l + lanes, ..`, sums each block's products in element order from zero, adds the block sums
    /// into one accumulator in turn, and the lanes' accumulators meet in a subgroup add, modelled
    /// as [`adjacent_tree`]. A different width cuts the blocks into different accumulators, so
    /// each width is its own order. The shader's sums are not `precise`, so a compiler may
    /// contract each block's multiply and add: `fused` is that reading, one FMA a term, which
    /// needs the operands and so is summed by [`dot_in_order`]; `measure_reduction_orders`
    /// reports which of the two a device runs.
    LaneBlocks { lanes: usize, fused: bool },
    /// The one-row loop of `native_gemv_bf16.comp` (BF16 and F16 builds) over a 4-byte-aligned
    /// weight: [`DOT8_LANES`] lanes, each taking chunks of [`DOT8_CHUNK`] elements added in
    /// `DOT8_CHUNK_ORDER`, two chunks `DOT8_LANES * DOT8_CHUNK` elements apart per step
    /// (`acc += dot(A) + dot(B)`) while a second exists and one otherwise, the lanes then summed by
    /// [`adjacent_tree`]. The chunk and lane orders are what RADV's compiler produces, not what the
    /// source writes. `native_gemv_bf16_anyk.comp` and `native_mrow_bf16` sum in
    /// [`Order::Dot8Rows`]' shape, which this stands for only at one chunk per lane
    /// (`k <= DOT8_LANES * DOT8_CHUNK`, where every case of theirs is), and as a floor, not bit for
    /// bit: the order test runs `native_bf16` alone. The F16 multi-row builds are held to it at one
    /// chunk per lane too.
    Dot8,
    /// The multi-row loop of `native_gemv_bf16.comp` over a 4-byte-aligned weight: the lanes and
    /// steps of [`Order::Dot8`], but a step sums each vec4 component across both of its chunks
    /// (`wA0*xA0 + wA1*xA1 + wB0*xB0 + wB1*xB1`) and then adds the four components once,
    /// `(x + y) + (z + w)`, both as the source writes them. The harness holds that loop to this
    /// only where a lane has a second chunk (`k > DOT8_LANES * DOT8_CHUNK`); up to there no sum
    /// crosses chunks and it takes [`Order::Dot8`]. A compiler may reassociate both sums and
    /// RADV's does, so this is a floor of the right class, not a bit-for-bit model;
    /// `measure_reduction_orders` reports how far a device is from it.
    Dot8Rows,
    /// The odd-offset loop of `native_gemv_bf16.comp`, one row or several: the lanes of
    /// [`Order::Dot8`], one chunk a step (`acc += dot(chunk)`), each chunk in its order.
    Dot8Odd,
    /// One f32 FMA accumulator per K slice in element order (`native_gemm_fma.comp -DWIDE`), with
    /// the `splits` slice partials then added in f32 first to last. `splits = 1` is the direct
    /// tile. Needs the operands, not pre-rounded products, so it is summed by [`dot_in_order`].
    SequentialFma { splits: usize },
    /// `native_gemm_kq_fma.comp`: in each of the `splits` K slices, every [`BLOCK`]-element run is
    /// summed with FMAs in element order from zero and the run sums are added to the slice's sum
    /// in f32 first to last; the slice sums are then added in f32 first to last
    /// (`splitk_reduce.comp`). `splits = 1` is the direct tile. Needs the operands, not
    /// pre-rounded products, so it is summed by [`dot_in_order`].
    BlockedFma { splits: usize },
    /// RDNA3's WMMA accumulate over f16 operands, [`coopmat_rdna3_dot`]: K cut into `splits`
    /// ranges as the split-K tile cuts it (1 for a tile without split-K), each accumulated from
    /// zero, then the partials added in f32 first to last. It needs the operands, not the
    /// products, so it is summed by [`dot_in_order`]. A fresh-accumulator tile (`fresh_bk`,
    /// `gemm.coopmat_fresh_acc`) cuts each range further into runs of that many K, each
    /// accumulated from zero and added into the range's running sum in f32 first to last
    /// ([`coopmat_fresh_acc_dot`]); `None` is one run per range.
    CoopmatRdna3 {
        splits: usize,
        fresh_bk: Option<usize>,
    },
    /// RDNA4's WMMA accumulate over f16 operands, [`coopmat_rdna4_dot`], split and cut into
    /// fresh-accumulator runs as [`Order::CoopmatRdna3`] is.
    CoopmatRdna4 {
        splits: usize,
        fresh_bk: Option<usize>,
    },
    /// The Xe1 matrix unit's accumulate over f16 or bf16 operands, [`coopmat_xe1_dot`], split and
    /// cut into fresh-accumulator runs as [`Order::CoopmatRdna3`] is.
    CoopmatXe1 {
        splits: usize,
        fresh_bk: Option<usize>,
    },
}

/// The halving tree over lane values: `red[t] += red[t + stride]` for `stride = n/2 .. 1`.
pub fn halving_tree(mut red: Vec<f32>) -> f32 {
    let mut stride = red.len() / 2;
    while stride > 0 {
        for t in 0..stride {
            red[t] += red[t + stride];
        }
        stride /= 2;
    }
    red[0]
}

/// The lanes of a `native_gemv_bf16.comp` workgroup (its `local_size_x`).
pub const DOT8_LANES: usize = 64;

/// The elements of one of its chunks: the two `vec4` activations and the `uvec4` of weights a
/// lane takes at once.
pub const DOT8_CHUNK: usize = 8;

/// The order the elements of one `Dot8` chunk are added in, from the first to the last: the
/// source writes `((p0 + p4) + (p1 + p5)) + ((p2 + p6) + (p3 + p7))`, but GLSL lets a compiler
/// reassociate a sum that is not `precise`, and RADV's turns it into this chain (measured on both
/// devices tested, with Mesa 26.3.1, by which pairs of single-element terms meet before a 2^24
/// one does). It is the order the floor of every `Dot8` case uses, on any device: the floor needs
/// the right class statistically, not this driver's exact choice. `measure_reduction_orders`
/// re-checks it on whatever device it runs on, and prints where it differs.
const DOT8_CHUNK_ORDER: [usize; DOT8_CHUNK] = [3, 7, 2, 6, 5, 1, 0, 4];

/// The sum over lane values `v` as a subgroup add on RADV combines them: neighbours first, then
/// pairs of pairs (`v[i] += v[i + stride]` for `stride = 1, 2, 4 ..`), measured by the same
/// method (RADV, Mesa 26.3.1). Used as the floor's lane order everywhere; another driver's
/// subgroup add may differ, which `measure_reduction_orders` reports.
pub fn adjacent_tree(mut v: Vec<f32>) -> f32 {
    adjacent_tree_in(&mut v)
}

/// [`adjacent_tree`] over `v` in place.
pub(super) fn adjacent_tree_in(v: &mut [f32]) -> f32 {
    let mut stride = 1;
    while stride < v.len() {
        for i in (0..v.len()).step_by(2 * stride) {
            v[i] += v[i + stride];
        }
        stride *= 2;
    }
    v[0]
}

/// The f32 sum of `terms` (already rounded products, in element order) in `order`.
pub fn sum_in_order(order: Order, terms: &[f32]) -> f32 {
    match order {
        Order::Sequential => terms.iter().fold(0.0, |acc, &t| acc + t),
        Order::LaneTree { lanes, vec, split2 } => {
            let sets = if split2 { 2 } else { 1 };
            let mut acc = vec![0.0f32; lanes * sets * vec];
            for (e, &t) in terms.iter().enumerate() {
                let chunk = e / vec;
                let (lane, set) = (chunk % lanes, (chunk / lanes) % sets);
                acc[(lane * sets + set) * vec + e % vec] += t;
            }
            let lane_value = |lane: usize| {
                let v: Vec<f32> = (0..vec)
                    .map(|c| (0..sets).fold(0.0, |a, set| a + acc[(lane * sets + set) * vec + c]))
                    .collect();
                match v.as_slice() {
                    [x] => *x,
                    [x, y, z, w] => (x + y) + (z + w),
                    other => panic!("no lane combine for {} accumulators", other.len()),
                }
            };
            halving_tree((0..lanes).map(lane_value).collect())
        }
        Order::Dot8 | Order::Dot8Rows | Order::Dot8Odd => {
            let chunks = terms.len() / DOT8_CHUNK;
            let dot = |c: usize| {
                let p = &terms[c * DOT8_CHUNK..(c + 1) * DOT8_CHUNK];
                DOT8_CHUNK_ORDER.iter().fold(0.0f32, |acc, &e| acc + p[e])
            };
            // One step of the multi-row loop over the chunk `c` and, where it has one, the
            // chunk `DOT8_LANES` chunks on.
            let rows_step = |c: usize, pair: Option<usize>| {
                let component = |i: usize| {
                    let at = |c: usize| c * DOT8_CHUNK + i;
                    let first = terms[at(c)] + terms[at(c) + 4];
                    pair.map_or(first, |d| first + terms[at(d)] + terms[at(d) + 4])
                };
                (component(0) + component(1)) + (component(2) + component(3))
            };
            let lanes: Vec<f32> = (0..DOT8_LANES)
                .map(|t| {
                    if order == Order::Dot8Odd {
                        return (t..chunks)
                            .step_by(DOT8_LANES)
                            .fold(0.0, |acc, c| acc + dot(c));
                    }
                    (t..chunks).step_by(2 * DOT8_LANES).fold(0.0, |acc, c| {
                        let pair = Some(c + DOT8_LANES).filter(|&d| d < chunks);
                        acc + match order {
                            Order::Dot8Rows => rows_step(c, pair),
                            _ => pair.map_or_else(|| dot(c), |d| dot(c) + dot(d)),
                        }
                    })
                })
                .collect();
            adjacent_tree(lanes)
        }
        Order::LaneBlocks {
            lanes,
            fused: false,
        } => lane_blocks(lanes, terms.len().div_ceil(BLOCK), |b| {
            let end = terms.len().min((b + 1) * BLOCK);
            terms[b * BLOCK..end].iter().fold(0.0f32, |a, &t| a + t)
        }),
        Order::LaneBlocks { fused: true, .. }
        | Order::SequentialFma { .. }
        | Order::BlockedFma { .. }
        | Order::CoopmatRdna3 { .. }
        | Order::CoopmatRdna4 { .. }
        | Order::CoopmatXe1 { .. } => {
            panic!("this accumulate reads the operands, not the products: use dot_in_order")
        }
    }
}

/// [`Order::LaneBlocks`]'s lanes over `blocks` blocks, each block's sum given by `block`.
fn lane_blocks(lanes: usize, blocks: usize, block: impl Fn(usize) -> f32) -> f32 {
    adjacent_tree(
        (0..lanes)
            .map(|l| {
                (l..blocks)
                    .step_by(lanes)
                    .fold(0.0f32, |acc, b| acc + block(b))
            })
            .collect(),
    )
}

/// The f32 dot product of `x` and `w` in `order`: the products rounded to f32 and summed by
/// [`sum_in_order`], or the coopmat unit's accumulate over the operands.
pub fn dot_in_order(order: Order, x: &[f32], w: &[f32]) -> f32 {
    match order {
        Order::SequentialFma { splits } => {
            assert_eq!(x.len(), w.len());
            assert!(splits >= 1, "a dot product has at least one K range");
            assert!(
                x.len().is_multiple_of(splits),
                "K ({}) must divide evenly across {splits} slices",
                x.len()
            );
            let chunk = x.len() / splits;
            x.chunks(chunk)
                .zip(w.chunks(chunk))
                .fold(0.0f32, |total, (xs, ws)| {
                    let partial = xs
                        .iter()
                        .zip(ws)
                        .fold(0.0f32, |acc, (&a, &b)| a.mul_add(b, acc));
                    total + partial
                })
        }
        Order::BlockedFma { splits } => {
            assert_eq!(x.len(), w.len());
            assert!(splits >= 1, "a dot product has at least one K range");
            assert!(
                x.len().is_multiple_of(splits),
                "K ({}) must divide evenly across {splits} slices",
                x.len()
            );
            let chunk = x.len() / splits;
            x.chunks(chunk)
                .zip(w.chunks(chunk))
                .fold(0.0f32, |total, (xs, ws)| {
                    let slice =
                        xs.chunks(BLOCK)
                            .zip(ws.chunks(BLOCK))
                            .fold(0.0f32, |sum, (xb, wb)| {
                                sum + xb
                                    .iter()
                                    .zip(wb)
                                    .fold(0.0f32, |acc, (&a, &b)| a.mul_add(b, acc))
                            });
                    total + slice
                })
        }
        Order::LaneBlocks { lanes, fused: true } => {
            assert_eq!(x.len(), w.len());
            lane_blocks(lanes, x.len().div_ceil(BLOCK), |b| {
                let range = b * BLOCK..x.len().min((b + 1) * BLOCK);
                x[range.clone()]
                    .iter()
                    .zip(&w[range])
                    .fold(0.0f32, |acc, (&a, &b)| a.mul_add(b, acc))
            })
        }
        Order::CoopmatRdna3 { splits, fresh_bk } => match fresh_bk {
            None => coopmat_rdna3_dot(x, w, splits),
            Some(bk) => coopmat_fresh_acc_dot(coopmat_rdna3_dot, x, w, splits, bk),
        },
        Order::CoopmatRdna4 { splits, fresh_bk } => match fresh_bk {
            None => coopmat_rdna4_dot(x, w, splits),
            Some(bk) => coopmat_fresh_acc_dot(coopmat_rdna4_dot, x, w, splits, bk),
        },
        Order::CoopmatXe1 { splits, fresh_bk } => match fresh_bk {
            None => coopmat_xe1_dot(x, w, splits),
            Some(bk) => coopmat_fresh_acc_dot(coopmat_xe1_dot, x, w, splits, bk),
        },
        other => {
            let terms: Vec<f32> = x.iter().zip(w).map(|(a, b)| a * b).collect();
            sum_in_order(other, &terms)
        }
    }
}

#[cfg(test)]
#[path = "order/order_tests.rs"]
mod tests;
