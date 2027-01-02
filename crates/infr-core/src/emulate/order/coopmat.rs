//! The accumulates of the cooperative-matrix units, split-K and fresh-accumulator tiles included.

use half::f16;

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
/// pairs `(x, w)` at K = 2i and 2i + 1. The rule as fitted (docs/testing/gpu-tolerance/findings.md, "The
/// RDNA3 cooperative-matrix accumulate", has what it was fitted on; it was not fitted on other
/// tiles or on non-AMD devices):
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
/// pairs `(x, w)` at consecutive K. The rule as fitted (docs/testing/gpu-tolerance/findings.md, "The RDNA4
/// cooperative-matrix accumulate", has what it was fitted on; one probed output, far below `E`,
/// does not follow it), with `h` = [`COOPMAT_PRODUCT_HEADROOM`] and `A` = [`COOPMAT_ALIGN_BITS`]:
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

/// The K one Xe1 matrix multiply-add takes: eight steps of a pair of products each.
const COOPMAT_XE1_K: usize = 16;

/// The bits the Xe1 matrix unit keeps below a step's alignment exponent `E`: every addend is
/// floored to a multiple of `2^(E - COOPMAT_XE1_ALIGN_BITS)`, four places below the last of an f32
/// at `E`.
const COOPMAT_XE1_ALIGN_BITS: i32 = 27;

/// One step of the Xe1 matrix unit's accumulate: the running sum `acc` and the products of two
/// operand pairs `(x, w)` at consecutive K.
///
/// `E` is the largest of `acc`'s exponent and each nonzero product's operand-exponent sum, with no
/// headroom for a product of two or more. The running sum and both products are floored toward
/// negative infinity to a multiple of `2^(E - COOPMAT_XE1_ALIGN_BITS)`, and their exact sum is
/// rounded once to f32, to nearest even. The three are multiples of that quantum under `2^(E + 2)`,
/// so the sum has under 32 significant bits and is exact in f64.
fn coopmat_xe1_pair(acc: f32, pair: [(f32, f32); 2]) -> f32 {
    let products = pair.map(|(x, w)| f64::from(x) * f64::from(w));
    let Some(e) = pair
        .iter()
        .filter(|&&(x, w)| x != 0.0 && w != 0.0)
        .map(|&(x, w)| exponent_of(x) + exponent_of(w))
        .chain((acc != 0.0).then(|| exponent_of(acc)))
        .max()
    else {
        return acc;
    };
    let q = 2f64.powi(e - COOPMAT_XE1_ALIGN_BITS);
    let sum: f64 = [f64::from(acc), products[0], products[1]]
        .map(|v| floor_to_multiple(v, q))
        .iter()
        .sum();
    sum as f32
}

/// One 8x8x16 multiply-add of the Xe1 (DG2) matrix unit for one output: the accumulator `acc` and
/// `x · w` over at most `COOPMAT_XE1_K` operands, already rounded to f16 or bf16; missing ones
/// are zero. The rule as fitted (docs/testing/gpu-tolerance/findings.md, "The Xe1 cooperative-matrix
/// accumulate", has what it was fitted on and what tested it):
///
/// - The products are taken in pairs, K and K + 1, one pair a step (`coopmat_xe1_pair`).
/// - Two sums run beside each other: the even steps from `acc`, the odd ones from zero.
/// - The two are then added in f32, to nearest even.
///
/// Every cut is a plain floor, so the error is one-signed (down).
///
/// # Panics
///
/// On an operand or an `acc` that is infinite, NaN or nonzero under f32's least normal value (a
/// bf16 subnormal), also beside a zero, and where one of the two sums the step ends with, or their
/// sum, is: the rule was not measured there. A sum between two pairs is not checked. Finite f16
/// operands and the sums of their products do not reach that.
pub fn coopmat_xe1_step(acc: f32, x: &[f32], w: &[f32]) -> f32 {
    assert_eq!(x.len(), w.len());
    assert!(x.len() <= COOPMAT_XE1_K, "got a K of {}", x.len());
    let measured = |v: f32| {
        assert!(
            v == 0.0 || v.is_normal(),
            "the unit was not measured on {v}"
        );
        v
    };
    x.iter().chain(w).chain([&acc]).for_each(|&v| {
        measured(v);
    });
    let at = |k: usize| {
        (
            x.get(k).copied().unwrap_or(0.0),
            w.get(k).copied().unwrap_or(0.0),
        )
    };
    let [even, odd] = [(acc, 0), (0.0, 2)].map(|(start, first)| {
        (first..COOPMAT_XE1_K)
            .step_by(4)
            .fold(start, |sum, k| coopmat_xe1_pair(sum, [at(k), at(k + 1)]))
    });
    measured(measured(even) + measured(odd))
}

/// The Xe1 matrix unit's dot product of `x` and `w` (equal lengths, operands already rounded to f16
/// or bf16), the sum an 8x8x16 tile computes on that unit: [`coopmat_xe1_step`] over each
/// `COOPMAT_XE1_K` from a zero accumulator, K cut as the split-K tile cuts it (`splits = 1` is a
/// tile without split-K).
pub fn coopmat_xe1_dot(x: &[f32], w: &[f32], splits: usize) -> f32 {
    coopmat_split_k_sum(x, w, splits, |x, w| {
        x.chunks(COOPMAT_XE1_K)
            .zip(w.chunks(COOPMAT_XE1_K))
            .fold(0.0f32, |acc, (x, w)| coopmat_xe1_step(acc, x, w))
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
/// `splits` K ranges, cut as `coopmat_split_k_sum` cuts them, is accumulated in runs of `bk` K (the
/// tile's `BK`), every run from a zero accumulator by the unit's own accumulate (`unit_dot`:
/// [`coopmat_rdna3_dot`], [`coopmat_rdna4_dot`] or [`coopmat_xe1_dot`], one range), and the runs'
/// results are added into the range's running sum in f32, to nearest even, first to last
/// (`acc = acc + t` after each tile). The unit's bias therefore grows over `bk` K at a time, not
/// over the range.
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

#[cfg(test)]
#[path = "coopmat_tests.rs"]
mod tests;
