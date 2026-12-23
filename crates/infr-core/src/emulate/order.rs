//! The reduction orders the per-kernel precision harness models, and the host f32 evaluators that
//! sum in them: the lane and halving trees, the coopmat units' accumulates, the int8 kernels'
//! block terms and the attention kernels' shapes.
//!
//! The harness items its comments name (tests and helpers such as `measure_reduction_orders`) are
//! in `infr-vulkan`'s test-only `kernel_precision` module.

use super::{Quantized, BLOCK};
use crate::precision::MinSum;
use crate::tensor::DType;
use half::f16;

/// The reduction order of a kernel, which sets the floor its RMS is held to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// One accumulator over the terms in element order (`native_gemm_fma.comp`'s k loop).
    Sequential,
    /// `lanes` threads, each with `vec` accumulators: element `e` is in chunk `e / vec`, which
    /// lane `chunk % lanes` takes, into accumulator `e % vec`; with `split2`, a lane's
    /// alternate chunks go to a second set of accumulators added to the first at the end
    /// (`linear_f32_mo.comp`'s `a0`/`a1`). A lane's accumulators combine as `(x + y) + (z + w)`,
    /// and the lanes by a halving tree (`red[t] += red[t + stride]`).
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
    /// weight: 64 lanes, each taking chunks of 8 elements added in `DOT8_CHUNK_ORDER`, two
    /// chunks 512 elements apart per step (`acc += dot(A) + dot(B)`) while a second exists and
    /// one otherwise, the lanes then summed by [`adjacent_tree`]. The chunk and lane orders are
    /// what RADV's compiler produces, not what the source writes. `linear_bf16.comp` and
    /// `native_mrow_bf16` sum in [`Order::Dot8Rows`]' shape, which this stands for only at one
    /// chunk per lane, as at k = 512 (every case of theirs is there), and as a floor, not bit for
    /// bit: the order test runs `native_bf16` alone. The F16 multi-row builds are held to it at
    /// one chunk per lane too.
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
    /// One f32 FMA accumulator per K slice in element order (`native_gemm_kq_fma.comp`), with the
    /// `splits` slice partials then added in f32 first to last (`splitk_reduce.comp`). `splits = 1`
    /// is the direct tile. Needs the operands, not pre-rounded products, so it is summed by
    /// [`dot_in_order`].
    SequentialFma { splits: usize },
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
            // chunk 512 elements on.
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
        | Order::CoopmatRdna3 { .. }
        | Order::CoopmatRdna4 { .. } => {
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
        other => {
            let terms: Vec<f32> = x.iter().zip(w).map(|(a, b)| a * b).collect();
            sum_in_order(other, &terms)
        }
    }
}

/// How far above a product's operand-exponent sum ([`coopmat_exponent`]) RDNA3's WMMA puts the
/// alignment exponent `E`, and RDNA4's puts a pair's: a product of two mantissas in `[1, 2)` is
/// under 4, so `E` is at or above every product's leading bit.
const COOPMAT_PRODUCT_HEADROOM: i32 = 2;

/// The bits a WMMA unit keeps below its alignment exponent `E` (RDNA4's, a pair's or a group's):
/// every addend is cut to a multiple of `2^(E - COOPMAT_ALIGN_BITS)`, the same on RDNA3 and RDNA4
/// as fitted.
const COOPMAT_ALIGN_BITS: i32 = 26;

/// The K the split-K tile stages at a time, to which each split's K range is rounded up: the `BK`
/// of `native_gemm_warp_f16_sk` as built, which
/// `the_split_k_tile_bk_is_the_built_kernels` reads back from its preprocessed source.
pub const SPLIT_K_TILE_BK: usize = 64;

/// The exponent of a normal f32 `v`, `floor(log2 |v|)`.
fn exponent_of(v: f32) -> i32 {
    assert!(v.is_normal(), "{v} has no normal exponent");
    ((v.to_bits() >> 23) & 0xff) as i32 - 127
}

/// The exponent RDNA3's and RDNA4's WMMA read off a nonzero f16 operand: its own, with a subnormal
/// taken at f16's least normal exponent.
fn coopmat_exponent(v: f16) -> i32 {
    exponent_of(v.to_f32().abs().max(f16::MIN_POSITIVE.to_f32()))
}

/// The alignment exponent of a pair of products of operand pairs `(x, w)`: the largest of the
/// nonzero products' operand-exponent sums ([`coopmat_exponent`]) plus
/// [`COOPMAT_PRODUCT_HEADROOM`], or `None` where both products are zero. RDNA3's `E` is this over
/// its step's pair; RDNA4's `Ep` is this over each pair of a group.
fn coopmat_alignment_exponent(pair: [(f16, f16); 2]) -> Option<i32> {
    pair.iter()
        .filter(|&&(x, w)| x.to_f32() * w.to_f32() != 0.0)
        .map(|&(x, w)| coopmat_exponent(x) + coopmat_exponent(w) + COOPMAT_PRODUCT_HEADROOM)
        .max()
}

/// One step of RDNA3's WMMA accumulate: the accumulator `acc` and the products of the operand
/// pairs `(x, w)` at K = 2i and 2i + 1. The rule as fitted (docs/testing/gpu-tolerance.md, "The
/// RDNA3 cooperative-matrix accumulate", has what it was fitted on, `B-XTX-COOPMAT-ACCUM-NOISE` in
/// docs/backlog.md what it was not):
///
/// - `E` is the largest of each nonzero product's operand-exponent sum plus
///   `COOPMAT_PRODUCT_HEADROOM` and, when `acc` is not zero, `acc`'s own exponent; the quantum is
///   `Q = 2^(E - COOPMAT_ALIGN_BITS)`, and `m(v)` is `|v|` truncated to a multiple of `Q`.
/// - A product enters as `m(p)` when positive and `-(m(p) + Q)` when negative; a zero product
///   whose operands' signs differ (a negative zero) enters as `-Q`.
/// - The accumulator enters as `m(acc)` when positive and `-m(acc) + 2Q` when negative.
/// - The exact sum of those terms is rounded to f32, to nearest even. Where both products are
///   zero the accumulator is unchanged.
///
/// The zero-product parts are the least determined. Zero products were in the fitted inputs (a
/// `+0` operand times either sign), but no `-0` operand was, so its sign is inferred. Whether a
/// zero product's operand-exponent sum (a zero read at -14) counts toward `E` is unknown too: it
/// would only show for a zero beside a large partner with a small accumulator, and no input
/// measured so far is known to separate the two (in `exact_inputs` such a zero gives
/// `-14 + 12 + 2 = 0`, under the `E` of 2 every nonzero product sets, and the harness's zero
/// blocks come after the accumulator is already large). A pair of zero products that re-rounded
/// the accumulator at its own exponent would land on the same value (a positive one truncates
/// nothing; a negative one moves `2Q`, a quarter of its ulp), so "unchanged" is one of the rules
/// the measurement cannot tell apart, not a measured fact.
///
/// Every term is a multiple of `Q` under `2^(E + 1) + 2Q`, so their sum has under 30 significant
/// bits and is exact in f64; the one rounding is the cast to f32.
pub fn coopmat_rdna3_step(acc: f32, pair: [(f16, f16); 2]) -> f32 {
    let products = pair.map(|(x, w)| x.to_f32() * w.to_f32());
    let Some(mut e) = coopmat_alignment_exponent(pair) else {
        return acc;
    };
    if acc != 0.0 {
        e = e.max(exponent_of(acc));
    }
    let q = 2f64.powi(e - COOPMAT_ALIGN_BITS);
    let m = |v: f32| (f64::from(v).abs() / q).trunc() * q;
    let mut sum = 0.0f64;
    for p in products {
        sum += if p > 0.0 {
            m(p)
        } else if p < 0.0 {
            -(m(p) + q)
        } else if p.is_sign_negative() {
            -q
        } else {
            0.0
        };
    }
    if acc > 0.0 {
        sum += m(acc);
    } else if acc < 0.0 {
        sum += -m(acc) + 2.0 * q;
    }
    sum as f32
}

/// RDNA3's WMMA dot product of `x` and `w` (equal lengths, a multiple of `SPLIT_K_TILE_BK` when
/// `splits > 1`), the floor of a coopmat tile on that unit. The operands are rounded to f16 first,
/// as the unit reads them (a bf16 weight is converted to f16 before it). K is cut as the split-K
/// tile cuts it (`coopmat_split_k_sum`); each range runs [`coopmat_rdna3_step`] over its pairs
/// from a zero accumulator. `splits = 1` is a tile without split-K.
pub fn coopmat_rdna3_dot(x: &[f32], w: &[f32], splits: usize) -> f32 {
    assert!(
        x.len().is_multiple_of(2),
        "the unit takes K in pairs; got {}",
        x.len()
    );
    coopmat_split_k_sum(x, w, splits, |x, w| {
        let (xp, wp) = (x.as_chunks::<2>().0, w.as_chunks::<2>().0);
        xp.iter().zip(wp).fold(0.0f32, |acc, (x, w)| {
            let pair = [0, 1].map(|i| (f16::from_f32(x[i]), f16::from_f32(w[i])));
            coopmat_rdna3_step(acc, pair)
        })
    })
}

/// The K of one group of RDNA4's WMMA step, the products it aligns and sums at once.
const COOPMAT_RDNA4_GROUP_K: usize = 4;

/// The order RDNA4's WMMA takes a step's four groups in, as K offsets (in units of
/// [`COOPMAT_RDNA4_GROUP_K`]) from the step's start, not K order.
const COOPMAT_RDNA4_GROUP_ORDER: [usize; 4] = [0, 2, 1, 3];

/// The K a RDNA4 WMMA step takes: each of its groups, once.
const COOPMAT_RDNA4_STEP_K: usize = COOPMAT_RDNA4_GROUP_ORDER.len() * COOPMAT_RDNA4_GROUP_K;

// A split-K range is a whole number of steps, so `as_chunks` in `coopmat_rdna4_dot` drops nothing.
const _: () = assert!(SPLIT_K_TILE_BK.is_multiple_of(COOPMAT_RDNA4_STEP_K));

/// `v` floored toward negative infinity to a multiple of `q`, a power of two: two's complement
/// truncation, so a negative value that is not a multiple moves down. `v / q` and the product back
/// are exact scalings by a power of two.
fn floor_to_multiple(v: f64, q: f64) -> f64 {
    (v / q).floor() * q
}

/// One group of RDNA4's WMMA accumulate: the accumulator `acc` and the products of four operand
/// pairs `(x, w)` at consecutive K. The rule as fitted (docs/testing/gpu-tolerance.md, "The RDNA4
/// cooperative-matrix accumulate", has what it was fitted on; `B-RDNA4-COOPMAT-ACCUM` what it was
/// not), with `h` = [`COOPMAT_PRODUCT_HEADROOM`] and `A` = [`COOPMAT_ALIGN_BITS`]:
///
/// - The group is two pairs, K and K + 1, K + 2 and K + 3. A pair's `Ep` is the largest of its
///   nonzero products' operand-exponent sums ([`coopmat_exponent`]) plus `h`; its sum is the exact
///   sum of its products, each floored toward negative infinity to a multiple of `2^(Ep - A)`
///   (a pair with no nonzero product takes no part).
/// - `E` is the largest `Ep` and, when `acc` is not zero, `acc`'s own exponent. With
///   `Q = 2^(E - A)`, the two pair sums and `acc` are each floored to a multiple of `Q`, and the
///   exact sum of those three is rounded once to f32, to nearest even.
/// - Where no product is nonzero the accumulator is unchanged.
///
/// Unlike [`coopmat_rdna3_step`] there is no offset on negative addends: every cut is a plain
/// floor, so the error is one-signed (down). Every pair product is under `2^Ep`, so a pair sum is
/// under `2^(Ep + 1)` in magnitude and a multiple of `2^(Ep - A)`; the three terms of the second
/// level are multiples of `Q` under `2^(E + 1)` each. Their sum has under 30 significant bits, so
/// it is exact in f64; the one rounding is the cast to f32.
fn coopmat_rdna4_group(acc: f32, group: [(f16, f16); COOPMAT_RDNA4_GROUP_K]) -> f32 {
    let pair_sums = [[group[0], group[1]], [group[2], group[3]]].map(|pair| {
        let products = pair.map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()));
        let ep = coopmat_alignment_exponent(pair)?;
        let q = 2f64.powi(ep - COOPMAT_ALIGN_BITS);
        Some((
            ep,
            products
                .map(|p| floor_to_multiple(p, q))
                .iter()
                .sum::<f64>(),
        ))
    });
    let Some(mut e) = pair_sums.iter().flatten().map(|&(ep, _)| ep).max() else {
        return acc;
    };
    if acc != 0.0 {
        e = e.max(exponent_of(acc));
    }
    let q = 2f64.powi(e - COOPMAT_ALIGN_BITS);
    let sums: f64 = pair_sums
        .iter()
        .flatten()
        .map(|&(_, sum)| floor_to_multiple(sum, q))
        .sum();
    (sums + floor_to_multiple(f64::from(acc), q)) as f32
}

/// One WMMA step of RDNA4's accumulate: the accumulator `acc` and the products of
/// [`COOPMAT_RDNA4_STEP_K`] operand pairs `(x, w)` at consecutive K, taken as four groups of
/// [`coopmat_rdna4_group`] in [`COOPMAT_RDNA4_GROUP_ORDER`], each from the accumulator the last
/// left.
fn coopmat_rdna4_step(acc: f32, step: [(f16, f16); COOPMAT_RDNA4_STEP_K]) -> f32 {
    COOPMAT_RDNA4_GROUP_ORDER.iter().fold(acc, |acc, &g| {
        let at = g * COOPMAT_RDNA4_GROUP_K;
        coopmat_rdna4_group(acc, [0, 1, 2, 3].map(|i| step[at + i]))
    })
}

/// RDNA4's WMMA dot product of `x` and `w`, as [`coopmat_rdna3_dot`] is RDNA3's (the operands
/// rounded to f16, K cut as the split-K tile cuts it, partials added in f32 first to last), with
/// each range running `coopmat_rdna4_step` over its K steps. K is a multiple of
/// `COOPMAT_RDNA4_STEP_K`.
pub fn coopmat_rdna4_dot(x: &[f32], w: &[f32], splits: usize) -> f32 {
    assert!(
        x.len().is_multiple_of(COOPMAT_RDNA4_STEP_K),
        "the unit takes K in steps of {COOPMAT_RDNA4_STEP_K}; got {}",
        x.len()
    );
    coopmat_split_k_sum(x, w, splits, |x, w| {
        let ((xs, rest), (ws, _)) = (
            x.as_chunks::<COOPMAT_RDNA4_STEP_K>(),
            w.as_chunks::<COOPMAT_RDNA4_STEP_K>(),
        );
        assert!(
            rest.is_empty(),
            "a K range of {} is not whole steps",
            x.len()
        );
        xs.iter().zip(ws).fold(0.0f32, |acc, (x, w)| {
            let step = std::array::from_fn(|i| (f16::from_f32(x[i]), f16::from_f32(w[i])));
            coopmat_rdna4_step(acc, step)
        })
    })
}

/// A coopmat unit's dot product of `x` and `w` (equal lengths, a multiple of `SPLIT_K_TILE_BK` when
/// `splits > 1`) cut into `splits` K ranges as the split-K tile cuts them (`kchunk` in
/// `native_gemm_warp.comp`, each rounded up to `SPLIT_K_TILE_BK`): `partial` is the unit's
/// accumulate of one range from a zero accumulator, and the partials are added in f32 first to
/// last, as `splitk_reduce.comp` adds its planes.
fn coopmat_split_k_sum(
    x: &[f32],
    w: &[f32],
    splits: usize,
    partial: impl Fn(&[f32], &[f32]) -> f32,
) -> f32 {
    assert_eq!(x.len(), w.len());
    assert!(splits >= 1, "a dot product has at least one K range");
    assert!(
        splits == 1 || x.len().is_multiple_of(SPLIT_K_TILE_BK),
        "the split-K tile takes K in multiples of {SPLIT_K_TILE_BK}; got {}",
        x.len()
    );
    let chunk = (x.len() / splits).div_ceil(SPLIT_K_TILE_BK) * SPLIT_K_TILE_BK;
    x.chunks(chunk)
        .zip(w.chunks(chunk))
        .fold(0.0f32, |total, (x, w)| total + partial(x, w))
}

/// The dot product of a fresh-accumulator coopmat tile (`gemm.coopmat_fresh_acc`): each of the
/// `splits` K ranges, cut as `coopmat_split_k_sum` cuts them, is accumulated in runs of `bk` K
/// (the tile's `BK`), every run from a zero accumulator by the unit's own accumulate (`unit_dot`:
/// [`coopmat_rdna3_dot`] or [`coopmat_rdna4_dot`], one range), and the runs' results are added into
/// the range's running sum in f32, to nearest even, first to last (`acc = acc + t` after each
/// tile). The unit's bias therefore grows over `bk` K at a time, not over the range.
pub fn coopmat_fresh_acc_dot(
    unit_dot: fn(&[f32], &[f32], usize) -> f32,
    x: &[f32],
    w: &[f32],
    splits: usize,
    bk: usize,
) -> f32 {
    coopmat_split_k_sum(x, w, splits, |x, w| {
        assert!(
            x.len().is_multiple_of(bk),
            "a K range of {} is not whole runs of {bk}",
            x.len()
        );
        x.chunks(bk)
            .zip(w.chunks(bk))
            .fold(0.0f32, |acc, (x, w)| acc + unit_dot(x, w, 1))
    })
}

/// One 32-element block of a weight as an int8 kernel reads it: the signed codes of its integer
/// dot, the scale of each 16-element half (the same twice for a format with one scale per block),
/// and the minimum it takes off against the activation block's sum (zero for a symmetric format).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WBlock {
    pub q: [i8; BLOCK],
    pub s: [f32; 2],
    pub m: f32,
}

/// The f16 at byte `at` of `b`, widened.
pub fn f16_at(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Q4_K's 6-bit scale and minimum of sub-block `j` from its 12 packed bytes (llama.cpp's
/// `get_scale_min_k4`).
fn q4k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

/// `bytes`, whole blocks of `dtype`, as the 32-element blocks an int8 kernel reads: from the GGUF
/// layouts (llama.cpp's `dequantize_row_*`, the Prism ML fork's for `PQ2_0`), element by element,
/// not from the shaders' word-wide unpacking. `the_weight_decomposition_is_the_host_dequant` holds
/// it to the host dequant.
pub fn decode(dtype: DType, bytes: &[u8]) -> Vec<WBlock> {
    let (epb, bpb) = crate::decode_spec::block_layout(dtype);
    assert!(
        bytes.len().is_multiple_of(bpb),
        "{} bytes are not whole {dtype:?} blocks",
        bytes.len()
    );
    let mut out = Vec::with_capacity(bytes.len() / bpb * epb / BLOCK);
    for blk in bytes.chunks(bpb) {
        match dtype {
            DType::Q8_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| blk[2 + j] as i8);
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4_0 => {
                let d = f16_at(blk, 0);
                let q = std::array::from_fn(|j| {
                    let byte = blk[2 + j % 16];
                    let nibble = if j < 16 { byte & 0xF } else { byte >> 4 };
                    nibble as i8 - 8
                });
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q5_0 => {
                let d = f16_at(blk, 0);
                let high = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let q = std::array::from_fn(|j| {
                    let byte = blk[6 + j % 16];
                    let nibble = if j < 16 { byte & 0xF } else { byte >> 4 };
                    (nibble | ((((high >> j) & 1) as u8) << 4)) as i8 - 16
                });
                out.push(WBlock {
                    q,
                    s: [d; 2],
                    m: 0.0,
                });
            }
            DType::Q4K => {
                let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
                let (sc, qs) = (&blk[4..16], &blk[16..144]);
                for j in 0..8 {
                    let (scale, min) = q4k_scale_min(sc, j);
                    let shift = 4 * (j % 2);
                    let q = std::array::from_fn(|e| ((qs[32 * (j / 2) + e] >> shift) & 0xF) as i8);
                    out.push(WBlock {
                        q,
                        s: [d * f32::from(scale); 2],
                        m: dmin * f32::from(min),
                    });
                }
            }
            DType::Q6K => {
                let d = f16_at(blk, 208);
                for b in 0..8 {
                    let (h, part) = (b / 4, b % 4);
                    let ql = &blk[64 * h..64 * h + 64];
                    let qh = &blk[128 + 32 * h..128 + 32 * h + 32];
                    let sc = &blk[192 + 8 * h..192 + 8 * h + 8];
                    let q = std::array::from_fn(|l| {
                        let (low, shift) = match part {
                            0 => (ql[l] & 0xF, 0),
                            1 => (ql[l + 32] & 0xF, 2),
                            2 => (ql[l] >> 4, 4),
                            _ => (ql[l + 32] >> 4, 6),
                        };
                        (low | (((qh[l] >> shift) & 3) << 4)) as i8 - 32
                    });
                    let scale = |i: usize| d * f32::from(sc[i] as i8);
                    out.push(WBlock {
                        q,
                        s: [scale(2 * part), scale(2 * part + 1)],
                        m: 0.0,
                    });
                }
            }
            DType::Q2_0 | DType::Pq2_0 => {
                // One f16 scale, then 2 bits an element in element order, `q - 1` times the scale.
                let d = f16_at(blk, 0);
                for codes in blk[2..].chunks(BLOCK / 4) {
                    let q =
                        std::array::from_fn(|j| ((codes[j / 4] >> (2 * (j % 4))) & 3) as i8 - 1);
                    out.push(WBlock {
                        q,
                        s: [d; 2],
                        m: 0.0,
                    });
                }
            }
            other => panic!("no int8 case over {other:?} weights"),
        }
    }
    out
}

/// One block of one output as the kernel's arithmetic sees it: the activation scale and stored
/// sum, the weight's half scales and minimum, and the exact integer dot of each half.
#[derive(Clone, Copy, Debug)]
pub struct BlockTerm {
    pub da: f32,
    pub sa: f32,
    pub s: [f32; 2],
    pub m: f32,
    pub i: [i32; 2],
}

/// The terms of one output: activation row `q` against the weight row `w`, the minimum taken
/// against the stored block sum as `min` says, or, for a format with no minimum (`None`), not
/// taken at all: those kernels have no minimum term, so a stored sum past f16's range (an
/// infinity) never reaches them.
pub fn block_terms(
    q: &Quantized,
    w: &[WBlock],
    min: Option<MinSum>,
) -> Result<Vec<BlockTerm>, String> {
    let mut out = Vec::with_capacity(w.len());
    block_terms_into(q, w, min, &mut out)?;
    Ok(out)
}

/// [`block_terms`] into `out`, which is emptied first: for a caller that forms many outputs'.
pub fn block_terms_into(
    q: &Quantized,
    w: &[WBlock],
    min: Option<MinSum>,
    out: &mut Vec<BlockTerm>,
) -> Result<(), String> {
    out.clear();
    for (b, wb) in w.iter().enumerate() {
        let codes = &q.codes[b * BLOCK..(b + 1) * BLOCK];
        let half = |h: usize| -> i32 {
            (h * 16..(h + 1) * 16)
                .map(|e| i32::from(codes[e]) * i32::from(wb.q[e]))
                .sum()
        };
        let sa = match (min, q.min_sum(b)) {
            (None, _) => 0.0,
            (Some(MinSum::Stored), Some(sa)) => sa,
            (min, _) => {
                return Err(format!(
                    "a weight minimum taken as {min:?}, which no case here models"
                ))
            }
        };
        out.push(BlockTerm {
            da: q.dact[b],
            sa,
            s: wb.s,
            m: wb.m,
            i: [half(0), half(1)],
        });
    }
    Ok(())
}

/// How a kernel forms a block's term and adds it to its accumulator, transcribed from the shader
/// (each multiply and add rounded as written, an explicit `fma` rounded once), with one exception
/// that RADV's measured association forces. `I` is the integer dot of the block (the sum of both
/// halves' for a one-scale format), `s` its scale, `m` and `sA` the minimum and the stored sum.
/// The per-kernel floor takes this form ([`Term::form`]); `candidates` lists the others a
/// conforming driver may take. What a driver computes is measured apart and declared beside the
/// term ([`ReduceOrder::Int8Lanes`]): RADV on RDNA2, RDNA3 and RDNA4 contracts
/// `native_mmv_mrow`'s multiply-adds. Where a build takes that by assumption, `infr-vulkan`'s
/// `RADV_RDNA3` says so.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Term {
    /// `acc = (acc + s·dA·I) − m·sA`. The source writes `acc += s·dA·I − m·sA`
    /// (`native_mmv_mrow`'s `f0 * da * float(dp) - f1 * sa`, `native_gemm_mmq_*`'s
    /// `dval * dl * float(qsum) - mm * sval`), but RADV adds the scaled dot to the accumulator
    /// first and takes the minimum term off after, an association the source does not mark
    /// `precise`, as `measure_reduction_orders`' Q4_K classes show. With no minimum (`m = 0`) the
    /// two forms are one.
    ScaledThenMinusMin,
    /// `acc += dA·(s₀·I₀ + s₁·I₁)` (`native_mmv_mrow`'s Q6_K arm).
    HalvesThenScale,
    /// `acc += dA·s₀·I₀; acc += dA·s₁·I₁` (`native_gemm_mmq_q6_k`'s loop over the halves).
    HalvesEachAdded,
    /// `t = fma(I·dA, s, acc); acc = fma(sA, −m, t)` (`native_gemm_dp4a_kq`'s and
    /// `native_gemm_i8cm_kq`'s one-scale arm; a symmetric format's second fma adds zero).
    FmaScaledThenMin,
    /// `dot = fma(I₀, s₀, I₁·s₁); acc = fma(dot, dA, acc)` (their two-scale arm).
    FmaHalves,
}

impl Term {
    /// The form the floor takes this term in.
    pub fn form(self) -> Form {
        match self {
            Term::ScaledThenMinusMin => Form::MinAfter,
            Term::HalvesThenScale => Form::Halves {
                inner: HalfFused::Neither,
                outer_fused: false,
            },
            Term::HalvesEachAdded => Form::EachAdded {
                fused: [false; 2],
                dot_first: false,
            },
            Term::FmaScaledThenMin => Form::FmaMin {
                dot_split: false,
                min_split: false,
            },
            Term::FmaHalves => Form::FmaHalves {
                inner_split: false,
                outer_split: false,
            },
        }
    }
}

/// Which product of `s₀·I₀ + s₁·I₁` a driver fuses into the add.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HalfFused {
    Neither,
    First,
    Second,
}

/// One evaluation of a block's term a conforming driver may take: how each multiply-add the
/// shader writes rounds, and the reassociations listed. Vulkan lets a driver contract `a·b + c`
/// into an fma or not, and GLSL lets one round an `fma()` outside a `precise` expression as a
/// multiply and an add, or reassociate an expression that is not `precise`; the forms enumerate
/// the contractions, Q4_K's minimum term taken after the scaled dot, and the scaled dot's
/// product taken as `s·(dA·I)`, not every reassociation (`B-S5E-LEFT`). With `x = s·dA`
/// (rounded), `M = m·sA` and the halves' `Iₕ`:
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Form {
    /// `acc + (x·I − M)`, every product rounded: as the one-scale sources write it.
    Written,
    /// `acc + fma(x, I, −M)`.
    WrittenDotFused,
    /// `acc + fma(−m, sA, x·I)`.
    WrittenMinFused,
    /// `(acc + x·I) − M`: the minimum taken after, nothing fused ([`Term::ScaledThenMinusMin`]).
    MinAfter,
    /// `fma(x, I, acc) − M`; with no minimum, the written form's add contracted.
    MinAfterDotFused,
    /// `fma(−m, sA, acc + x·I)`.
    MinAfterMinFused,
    /// `fma(−m, sA, fma(x, I, acc))`.
    MinAfterBothFused,
    /// `acc + (s·(dA·I) − M)`: the written form with the scaled dot's product reassociated.
    WrittenDotFirst,
    /// `(acc + s·(dA·I)) − M`; with no minimum, `acc + s·(dA·I)`.
    MinAfterDotFirst,
    /// `acc + dA·(s₀·I₀ + s₁·I₁)`, with `inner` fused into the halves' add and, where
    /// `outer_fused`, `fma(dA, ·, acc)`.
    Halves { inner: HalfFused, outer_fused: bool },
    /// `acc + (dA·sₕ)·Iₕ` for each half, or `fma(dA·sₕ, Iₕ, acc)` for a half `fused` names; or,
    /// where `dot_first`, `acc + sₕ·(dA·Iₕ)` for each.
    EachAdded { fused: [bool; 2], dot_first: bool },
    /// `t = fma(I·dA, s, acc); acc = fma(sA, −m, t)`, either fma split into a multiply and an add.
    FmaMin { dot_split: bool, min_split: bool },
    /// `fma(fma(I₀, s₀, I₁·s₁), dA, acc)`, either fma split.
    FmaHalves {
        inner_split: bool,
        outer_split: bool,
    },
}

/// `a·b + c` rounded once, or as a multiply then an add where `split`.
fn fma_or_split(a: f32, b: f32, c: f32, split: bool) -> f32 {
    if split {
        a * b + c
    } else {
        a.mul_add(b, c)
    }
}

impl Form {
    /// `acc` plus the block term `t`, as this form rounds it.
    pub fn add(self, acc: f32, t: &BlockTerm) -> f32 {
        let (i0, i1) = (t.i[0] as f32, t.i[1] as f32);
        let i = (t.i[0] + t.i[1]) as f32;
        let x = t.s[0] * t.da;
        let mn = t.m * t.sa;
        match self {
            Form::Written => acc + (x * i - mn),
            Form::WrittenDotFused => acc + x.mul_add(i, -mn),
            Form::WrittenMinFused => acc + (-t.m).mul_add(t.sa, x * i),
            Form::MinAfter => (acc + x * i) - mn,
            Form::MinAfterDotFused => x.mul_add(i, acc) - mn,
            Form::MinAfterMinFused => (-t.m).mul_add(t.sa, acc + x * i),
            Form::MinAfterBothFused => (-t.m).mul_add(t.sa, x.mul_add(i, acc)),
            Form::WrittenDotFirst => acc + (t.s[0] * (t.da * i) - mn),
            Form::MinAfterDotFirst => (acc + t.s[0] * (t.da * i)) - mn,
            Form::Halves { inner, outer_fused } => {
                let halves = match inner {
                    HalfFused::Neither => t.s[0] * i0 + t.s[1] * i1,
                    HalfFused::First => t.s[0].mul_add(i0, t.s[1] * i1),
                    HalfFused::Second => t.s[1].mul_add(i1, t.s[0] * i0),
                };
                if outer_fused {
                    t.da.mul_add(halves, acc)
                } else {
                    acc + t.da * halves
                }
            }
            Form::EachAdded { fused, dot_first } => [0, 1].into_iter().fold(acc, |acc, h| {
                let ih = t.i[h] as f32;
                if dot_first {
                    acc + t.s[h] * (t.da * ih)
                } else if fused[h] {
                    (t.da * t.s[h]).mul_add(ih, acc)
                } else {
                    acc + (t.da * t.s[h]) * ih
                }
            }),
            Form::FmaMin {
                dot_split,
                min_split,
            } => {
                let acc = fma_or_split(i * t.da, t.s[0], acc, dot_split);
                fma_or_split(t.sa, -t.m, acc, min_split)
            }
            Form::FmaHalves {
                inner_split,
                outer_split,
            } => {
                let dot = fma_or_split(i0, t.s[0], i1 * t.s[1], inner_split);
                fma_or_split(dot, t.da, acc, outer_split)
            }
        }
    }
}

/// How a kernel spreads an output's blocks over its threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Lanes {
    /// One thread adds every block in order (the tiled GEMMs: each thread owns its outputs).
    Sequential,
    /// `n` lanes, lane `l` adding blocks `l, l + n, ..` in order from zero, then the lanes summed
    /// by a subgroup add, which RADV combines as [`adjacent_tree`] (`native_mmv_mrow`: 16 lanes per
    /// output in the four-output `-DOUTS4` build, `subgroupClusteredAdd(.., 16)`; 64 in the
    /// two-output build, a `subgroupAdd` per subgroup and the subgroups' partials added in order,
    /// which for 32- or 64-wide subgroups is the same tree over 64).
    Strided(usize),
}

/// The reduction order of an int8 kernel: how each block's term is formed and added, and over how
/// many lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Int8Order {
    pub lanes: Lanes,
    pub term: Term,
}

/// The order a quantizer's subgroup add sums a block's products in, where its scale is an f32
/// and the sum therefore rounds ([`super::quantize_summing`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BlockSum {
    /// Element order: the host's sum, standing for a driver nothing is measured on.
    #[default]
    Elements,
    /// The tree of RADV's `subgroupAdd` over one lane per element ([`adjacent_tree`]):
    /// `quant_q8` pins 32 lanes to a 32-element block.
    SubgroupTree,
}

/// The order one dispatch's kernel sums in, as the backend declares it beside the precision
/// ([`crate::precision::DispatchTag::order`]): the kernel's own part, fixed by its source, and
/// the driver's, measured per device generation; a backend declares nothing where it has not
/// measured the driver's. One variant per reduction shape that is declared today.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ReduceOrder {
    /// The int8 kernels' block terms over their lanes ([`int8_dot_in_form`]).
    Int8Lanes {
        /// The kernel's lanes and block term.
        order: Int8Order,
        /// How the driver computes that term: which multiply-adds it contracts, and how it
        /// associates them.
        form: Form,
        /// The order the driver's quantizer sums a block's stored sum in, which the kernel
        /// reads as the factor of a weight's minimum.
        block_sum: BlockSum,
    },
}

/// The f32 value of one output from its block terms in `order`, each added in the floor's form
/// ([`Term::form`]).
pub fn int8_dot_in_order(order: Int8Order, terms: &[BlockTerm]) -> f32 {
    int8_dot_in_form(order.lanes, order.term.form(), terms)
}

/// The widest [`Lanes::Strided`] whose lane sums [`int8_dot_in_form`] keeps on the stack.
const MAX_STACK_LANES: usize = 64;

/// The f32 value of one output from its block terms over `lanes`, each term added in `form`.
pub fn int8_dot_in_form(lanes: Lanes, form: Form, terms: &[BlockTerm]) -> f32 {
    let lane = |blocks: &mut dyn Iterator<Item = &BlockTerm>| {
        blocks.fold(0.0f32, |acc, t| form.add(acc, t))
    };
    match lanes {
        Lanes::Sequential => lane(&mut terms.iter()),
        Lanes::Strided(n) => {
            let of_lane = |l| lane(&mut terms.iter().skip(l).step_by(n));
            // On the stack for the lane counts the kernels have: this runs once per output of
            // an emulated Linear.
            let mut on_stack = [0.0f32; MAX_STACK_LANES];
            match on_stack.get_mut(..n) {
                Some(sums) => {
                    for (l, sum) in sums.iter_mut().enumerate() {
                        *sum = of_lane(l);
                    }
                    adjacent_tree_in(sums)
                }
                None => adjacent_tree((0..n).map(of_lane).collect()),
            }
        }
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    /// 2^24, above which f32 steps by 2, so a 1 added to it alone is lost.
    const BIG: f32 = 16_777_216.0;

    /// `len` zero terms with `set` written in.
    fn sparse(len: usize, set: &[(usize, f32)]) -> Vec<f32> {
        let mut terms = vec![0.0; len];
        for &(at, v) in set {
            terms[at] = v;
        }
        terms
    }

    /// Each lane's blocks are every `lanes`-th one, summed block by block, then the lanes pair up
    /// neighbours first. The terms are chosen so that any other grouping rounds differently.
    #[test]
    fn the_lane_block_order_strides_blocks_over_the_lanes() {
        // Four blocks; the big term and the ones it can absorb sit where only the order says
        // which meet first.
        let terms = sparse(
            4 * BLOCK,
            &[(0, BIG), (BLOCK, 1.0), (2 * BLOCK, -BIG), (3 * BLOCK, 1.0)],
        );
        // 2 lanes: lane 0 has blocks 0 and 2 (BIG - BIG = 0), lane 1 blocks 1 and 3 (2).
        assert_eq!(
            sum_in_order(
                Order::LaneBlocks {
                    lanes: 2,
                    fused: false
                },
                &terms
            ),
            2.0
        );
        // 4 lanes: (BIG + 1) + (-BIG + 1) = BIG + (-BIG + 1) = 1.
        assert_eq!(
            sum_in_order(
                Order::LaneBlocks {
                    lanes: 4,
                    fused: false
                },
                &terms
            ),
            1.0
        );
        // 1 lane: blocks in order, (BIG + 1 - BIG) + 1 = 1.
        assert_eq!(
            sum_in_order(
                Order::LaneBlocks {
                    lanes: 1,
                    fused: false
                },
                &terms
            ),
            1.0
        );
        // The lanes pair up, they do not add in turn (which would give 0): (1 + BIG) + (1 - BIG).
        let lanes = sparse(
            4 * BLOCK,
            &[(0, 1.0), (BLOCK, BIG), (2 * BLOCK, 1.0), (3 * BLOCK, -BIG)],
        );
        assert_eq!(
            sum_in_order(
                Order::LaneBlocks {
                    lanes: 4,
                    fused: false
                },
                &lanes
            ),
            1.0
        );
        // Within a block the products add in element order: 1 is absorbed after BIG, and kept
        // before it.
        let block = sparse(BLOCK, &[(0, 1.0), (1, BIG), (2, -BIG)]);
        assert_eq!(
            sum_in_order(
                Order::LaneBlocks {
                    lanes: 8,
                    fused: false
                },
                &block
            ),
            0.0
        );
    }

    /// The fused reading rounds each product into the block's sum once: the part of `a * a` that
    /// an f32 product drops survives the add.
    #[test]
    fn the_fused_lane_block_order_keeps_what_the_product_rounds_away() {
        let a = 1.0f32 + 1.0 / 4096.0;
        let mut x = vec![0.0f32; BLOCK];
        let mut w = vec![0.0f32; BLOCK];
        (x[0], w[0]) = (-(a * a), 1.0);
        (x[1], w[1]) = (a, a);
        let order = |fused| Order::LaneBlocks { lanes: 8, fused };
        assert_eq!(dot_in_order(order(false), &x, &w), 0.0);
        assert_eq!(dot_in_order(order(true), &x, &w), 1.0 / 16_777_216.0);
    }

    /// Lane 0's four chunks (64 chunks of 8 apart) hold `BIG`, 1, 1 and 1. Paired steps add
    /// the last two ones to each other first; single steps lose each one in turn.
    #[test]
    fn the_odd_offset_loop_adds_one_chunk_a_step() {
        let terms = sparse(2048, &[(0, BIG), (512, 1.0), (1024, 1.0), (1536, 1.0)]);
        assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 2.0);
        assert_eq!(sum_in_order(Order::Dot8Odd, &terms), BIG);
    }

    /// The second chunk of a step holds two ones in one component: the multi-row loop adds each
    /// to `BIG` alone and loses both, where the one-row loop adds them to each other first.
    #[test]
    fn the_multi_row_step_sums_each_component_across_both_chunks() {
        let terms = sparse(1024, &[(0, BIG), (512, 1.0), (516, 1.0)]);
        assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 2.0);
        assert_eq!(sum_in_order(Order::Dot8Odd, &terms), BIG + 2.0);
        assert_eq!(sum_in_order(Order::Dot8Rows, &terms), BIG);
    }

    /// One chunk of `BIG` and three ones: the multi-row step adds `(x + y) + (z + w)`, losing
    /// the first 1 and keeping the other pair; the one-row chunk adds in `DOT8_CHUNK_ORDER`,
    /// all three ones before `BIG`, a tie that rounds up.
    #[test]
    fn the_multi_row_step_adds_its_components_in_pairs() {
        let terms = sparse(512, &[(0, BIG), (1, 1.0), (2, 1.0), (3, 1.0)]);
        assert_eq!(sum_in_order(Order::Dot8Rows, &terms), BIG + 2.0);
        assert_eq!(sum_in_order(Order::Dot8, &terms), BIG + 4.0);
    }

    /// RDNA3's WMMA accumulate on hand-worked pairs, each value derived from the rule in
    /// [`coopmat_rdna3_step`]'s doc. With `p0 = ±1` (exponent sum 0) and `p1 = ±1.5·2^-24` (sum
    /// -24), `E = 2` and `Q = 2^-24`, so `m(p1) = 2^-24`: a positive pair truncates `p1`, and each
    /// negative product lands one more `Q` down. Each case also says whether a plain f32 sum of the
    /// same products (in order, to nearest even) lands elsewhere, so the cases show which parts of
    /// the rule tell the unit from an f32 accumulate.
    #[test]
    fn the_rdna3_coopmat_accumulate_follows_its_rule_on_hand_worked_pairs() {
        let u = 2f32.powi(-24);
        let check = |x: &[f32], w: &[f32], want: f32, plain_differs: bool| {
            let got = coopmat_rdna3_dot(x, w, 1);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{x:?} · {w:?}: {got} != {want}"
            );
            let plain = dot_in_order(Order::Sequential, x, w);
            assert_eq!(
                plain.to_bits() != want.to_bits(),
                plain_differs,
                "{x:?} · {w:?}: the plain f32 sum is {plain}, the unit's {want}"
            );
        };
        let p1 = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
        // (+, +): 1 + m(p1) = 1 + 2^-24, a tie that rounds to even, 1. (f32: 1 + 2^-23.)
        check(&[1.0, p1.0], &[1.0, p1.1], 1.0, true);
        // (+, -): 1 - (m(p1) + Q) = 1 - 2^-23, exact.
        check(&[1.0, p1.0], &[1.0, -p1.1], 1.0 - 2.0 * u, false);
        // (-, +): -(1 + Q) + m(p1) = -1, exact. (f32: -(1 - 2^-23).)
        check(&[1.0, p1.0], &[-1.0, p1.1], -1.0, true);
        // (-, -): -(1 + Q) - (m(p1) + Q) = -(1 + 3·2^-24), a tie that rounds to even, -(1 + 2^-22).
        // (f32: -(1 + 1.5·2^-24) rounds to -(1 + 2^-23).)
        check(&[1.0, p1.0], &[-1.0, -p1.1], -(1.0 + 4.0 * u), true);
        // A negative zero product (+0 · -1) enters as -Q: 1 - 2^-24, exact. (f32: 1.)
        check(&[1.0, 0.0], &[1.0, -1.0], 1.0 - u, true);
        // A positive zero product enters as nothing.
        check(&[1.0, 0.0], &[1.0, 1.0], 1.0, false);
        // A negative accumulator. The first pair, -1.5 and +0: -(1.5 + 2^-24), a tie that rounds to
        // even, -1.5. The second, p = 1.5·2^-25 (exponent sum -25) and +0: E = max(-23, exponent of
        // -1.5 = 0) = 0, so Q = 2^-26 and m(p) = 3Q; the accumulator enters as -1.5 + 2Q, so the
        // sum is -1.5 + 5·2^-26, which rounds up to -(1.5 - 2^-23). (f32, or a +Q offset: -1.5.)
        check(
            &[-1.5, 0.0, 2f32.powi(-12), 0.0],
            &[1.0, 1.0, 1.5 * 2f32.powi(-13), 1.0],
            -(1.5 - 2f32.powi(-23)),
            true,
        );
        // A pair of zero products leaves the accumulator as it was, even a negative one.
        check(&[-1.5, 0.0, 0.0, 0.0], &[1.0, 1.0, 1.0, -1.0], -1.5, false);
        // A subnormal f16 operand is read at f16's least normal exponent; a normal one at its own.
        assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
        assert_eq!(coopmat_exponent(f16::MIN_POSITIVE), -14);
        assert_eq!(coopmat_exponent(f16::from_f32(-1.5)), 0);
    }

    /// RDNA4's WMMA accumulate on hand-worked steps, each value derived from the rule in
    /// [`coopmat_rdna4_group`]'s doc and run through the fitted reference model
    /// (`B-RDNA4-COOPMAT-ACCUM`). Each case says whether a plain f32 sum in K order lands
    /// elsewhere.
    #[test]
    fn the_rdna4_coopmat_accumulate_follows_its_rule_on_hand_worked_steps() {
        // `at` places the products `(x, w)` at those K offsets of one K = 16 step.
        let check = |at: &[(usize, f32, f32)], want: f32, plain_differs: bool| {
            let (mut x, mut w) = ([0.0f32; 16], [0.0f32; 16]);
            for &(k, a, b) in at {
                (x[k], w[k]) = (a, b);
            }
            let got = coopmat_rdna4_dot(&x, &w, 1);
            assert_eq!(got.to_bits(), want.to_bits(), "{at:?}: {got} != {want}");
            let plain = dot_in_order(Order::Sequential, &x, &w);
            assert_eq!(
                plain.to_bits() != want.to_bits(),
                plain_differs,
                "{at:?}: the plain f32 sum is {plain}, the unit's {want}"
            );
        };
        let u = 2f32.powi(-24);
        // A small negative product floors to -Q, not to zero: p0 = 1 (exponent sum 0, so Ep = 2 and
        // Q = 2^-24) and p1 = -2^-26 give 1 - 2^-24, exact. (Truncation: 1; f32: 1.)
        check(
            &[(0, 1.0, 1.0), (1, 2f32.powi(-13), -(2f32.powi(-13)))],
            1.0 - u,
            true,
        );
        // The pairs are summed before the group's cut: p0 = 1 alone in one pair, and 1.5·2^-24
        // twice in the other (Ep = -22, so its sum 3·2^-24 is exact there). The group's Q is 2^-24:
        // the sum floors to 3Q, and 1 + 3Q is a tie that rounds to even, 1 + 2^-22. (Each product
        // floored at Q on its own gives Q + Q: 1 + 2^-23. A plain f32 sum also lands on 1 + 2^-22.)
        let b = (2f32.powi(-12), 1.5 * 2f32.powi(-12));
        check(
            &[(0, 1.0, 1.0), (2, b.0, b.1), (3, b.0, b.1)],
            1.0 + 4.0 * u,
            false,
        );
        // A pair's sum is floored at the group's Q as a whole, so a negative one that is not a
        // multiple moves down: -0.75Q twice (Ep = -23) is -1.5Q, which floors to -2Q, and 1 - 2Q is
        // 1 - 2^-23, exact. (Truncating the pair sum: 1 - 2^-24. A plain f32 sum also lands on 1 -
        // 2^-23.)
        let n = (2f32.powi(-12), -1.5 * 2f32.powi(-13));
        check(
            &[(0, 1.0, 1.0), (2, n.0, n.1), (3, n.0, n.1)],
            1.0 - 2.0 * u,
            false,
        );
        // The groups run in K offsets 0, 8, 4, 12: with products 1, -1, 2^-24 and -1 at K = 0, 4,
        // 8, 12, the 2^-24 lands on the accumulator 1 (a tie, kept as 1) before the first -1
        // cancels it, so the sum is -1. In K order the 2^-24 would survive the cancellation: -1 +
        // 2^-24.
        check(
            &[(0, 1.0, 1.0), (4, -1.0, 1.0), (8, u, 1.0), (12, -1.0, 1.0)],
            -1.0,
            true,
        );
        // The same products with the K = 4 and K = 8 ones exchanged are the K-order sum of those.
        check(
            &[(0, 1.0, 1.0), (8, -1.0, 1.0), (4, u, 1.0), (12, -1.0, 1.0)],
            -1.0 + u,
            true,
        );
        // The accumulator is floored to the group's Q too: group 0 leaves -2^-10, group 8 adds
        // -2^-33 (-2^-10 - 2^-33, exact in f32), and group 4's product of 1 sets Q = 2^-24, so the
        // accumulator floors to -(2^-10 + 2^-24) and the sum is 1 - 2^-10 - 2^-24. (Truncating the
        // accumulator, or a plain f32 sum: 1 - 2^-10.)
        check(
            &[
                (0, -(2f32.powi(-10)), 1.0),
                (8, 2f32.powi(-24), -(2f32.powi(-9))),
                (4, 1.0, 1.0),
            ],
            1.0 - 2f32.powi(-10) - u,
            true,
        );
        // The accumulator takes part in E: group 0 leaves 1, and group 8's pair is -1.5·2^-24 and
        // 2^-40 (Ep = -22). With the accumulator's exponent, 0, Q = 2^-26: the pair sum floors to
        // -6Q, and 1 - 6Q = 1 - 1.5·2^-24 is a tie that rounds to even, 1 - 2^-23. With E = Ep
        // alone, Q = 2^-48 keeps the 2^-40 and the sum, just over that tie, rounds to 1 - 2^-24. (A
        // plain f32 sum also lands on 1 - 2^-23.)
        check(
            &[
                (0, 1.0, 1.0),
                (8, 1.5 * 2f32.powi(-12), -(2f32.powi(-12))),
                (9, 2f32.powi(-20), 2f32.powi(-20)),
            ],
            1.0 - 2.0 * u,
            false,
        );
        // A step with no nonzero product returns the accumulator unchanged. That is the early
        // return only: flooring an f32 accumulator at its own exponent is exact, so this cannot
        // tell "left alone" from "re-aligned"; here the first step leaves -1.5 and the second has
        // no products.
        let mut x = [0.0f32; 32];
        let mut w = [1.0f32; 32];
        (x[0], w[0]) = (-1.5, 1.0);
        assert_eq!(coopmat_rdna4_dot(&x, &w, 1), -1.5);
        // A subnormal f16 operand is read at f16's least normal exponent, as on RDNA3.
        assert_eq!(coopmat_exponent(f16::from_bits(1)), -14);
    }

    /// RDNA4's fresh-accumulator run on hand-worked steps (K = 32, runs of 16): step 0 leaves the
    /// accumulator at 1 (one product, `Ep = 2`, so `Q = 2^-24` and 1 is exact), and step 1's group
    /// holds `-1.125Q'` and `-0.75Q'` in two pairs, `Q' = 2^-26` (operand exponents sum to -26 and
    /// -27). One run over both steps aligns to the accumulator's exponent, so `Q = Q'` and the pair
    /// sums floor to `-2Q'` and `-Q'`: 1 - 3Q' = 1 - 0.75 ulp, which rounds to 1 - 2^-24. A fresh
    /// run takes step 1 from zero, where `Ep` is -24, `Q = 2^-50` keeps both products and their sum
    /// `-1.875Q'` is exact; added to 1 in f32 it is under half an ulp below 1, so the total is 1. A
    /// plain f32 sum also lands on 1; the run over the whole K is the plain unit's.
    #[test]
    fn the_fresh_accumulator_run_follows_its_rule_on_hand_worked_steps() {
        let (mut x, mut w) = ([0.0f32; 32], [0.0f32; 32]);
        (x[0], w[0]) = (1.0, 1.0);
        (x[16], w[16]) = (-1.125 * 2f32.powi(-13), 2f32.powi(-13));
        (x[18], w[18]) = (-1.5 * 2f32.powi(-14), 2f32.powi(-13));
        let u = 2f32.powi(-24);
        assert_eq!(coopmat_rdna4_dot(&x, &w, 1), 1.0 - u);
        let fresh = |bk| coopmat_fresh_acc_dot(coopmat_rdna4_dot, &x, &w, 1, bk);
        assert_eq!(fresh(16), 1.0);
        assert_eq!(
            fresh(32),
            1.0 - u,
            "one run over the whole K is the unit's plain dot"
        );
        assert_eq!(dot_in_order(Order::Sequential, &x, &w), 1.0);
        let order = |fresh_bk| Order::CoopmatRdna4 {
            splits: 1,
            fresh_bk,
        };
        assert_eq!(dot_in_order(order(Some(16)), &x, &w), 1.0);
        assert_eq!(dot_in_order(order(None), &x, &w), 1.0 - u);
    }
}
