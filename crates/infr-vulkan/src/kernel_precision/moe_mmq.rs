//! The batched MoE arm's expert GEMMs in the per-kernel GPU harness, and the two
//! measurements of the int8 routed-expert workarounds. The GEMMs (`native_gemm_mmq_*_xp*`,
//! plain and outlier) read the quantizer's outputs as the GPU stored them (downloaded after the
//! quantizer runs), so the GEMM is judged apart from the quantizer, as the dense int8 cases are.
//! The reference and bound are theirs (the leaves' `γ`), with each split block's remainder added
//! after the block's term as the `-DACT_HI` builds add it: one more leaf, `h·dl·q6`, for Q6_K; two
//! for Q4_K, `h·dl·q4` and `h·m`, each counted at its own size. Its shader writes `dl·q4 − mm` and
//! leaves the rounding of `dl·q4` to the compiler (RADV fuses it); two leaves bound it either way.
//! The floor is the `_xp` builds' accumulation with each multiply-add fused ([`MMQ_FLOOR`];
//! [`MmqFloor`] lists the models the order measurement tries), and every case checks that each
//! other model, an order a conforming driver may equally take, keeps its RMS within `RMS_MULTIPLE`
//! times the floor's ([`super::moe::conforming_floors`]). Each case also holds the GEMM's declared
//! precision to `int8(Q8_PLAIN)` or, for the outlier builds, `int8(Q8_OUTLIER)`. The tile builds
//! (`_xp`, `_xp32`, the wide `_xp128` and `_xp32w`) are pinned by their tuning parameters; the
//! paged (`_xpg*`) builds are not run (docs/backlog/per-kernel-moe-recurrent-cases.md).
//!
//! **Planted faults**: an expert GEMM that drops the outliers' remainders, and an outlier build's
//! tag held to the plain quantizer's precision.
//!
//! **The measurements** ([`measure_experts_hi`], [`measure_moe_float`]) are of the two MoE
//! workarounds docs/backlog/accuracy-workarounds.md lists. Both change a declared data type (the
//! outlier quantizer for the plain one, f32 activations for int8), and a kernel's own bound is
//! taken over the operands its descriptor rounds, so it excludes exactly the error they remove:
//! the measurements report each kernel's own bound and, beside it, the offsets from the product
//! over the unquantized activations ([`outlier_offsets`]), which is what those workarounds change.

use super::direct::{
    DirectCase, Judged, down_f32, measure_direct_orders, record, run_direct_family, up, up_f32,
    up_u32, zeros,
};
use super::int8::{
    INT8_LEAF_MULTIPLIES, MMV_N, MMV_TUNE, evaluate, halves, has_min, int8_order_of, mmv_stem,
    tensor_bytes, weight_bytes,
};
use super::moe::{
    FUSED, Floors, OUTLIER, OUTLIER_SWEEP, WRITTEN, conforming_floors, order_figures, outlier_rows,
    quant_bufs, stored,
};
use super::{Lcg, LinearRun, check_dispatch, run_linear};
use crate::VulkanBackend;
use crate::precision::{Q8_OUTLIER, Q8_PLAIN, int8};
use half::f16;
use infr_core::backend::BufferUsage;
use infr_core::emulate::order::{BlockTerm, WBlock, decode};
use infr_core::emulate::{self, BLOCK};
use infr_core::tensor::DType;
use infr_testkit::bound::{self, Score};

/// The case id of this family, as the table's rows name it.
pub(super) const CASE_IDS: [&str; 1] = ["moe_mmq"];

// ─── the cases ─────────────────────────────────────────────────────────────────────────

const MMQ_EXPERTS: usize = 8;
const MMQ_USED: usize = 2;
const MMQ_K: usize = 512;

/// The tokens an expert GEMM case routes: with [`routing`]'s skew toward the low experts, some
/// segments span more than one BM=32 row tile
/// (`the_expert_gemm_cases_name_their_orders_and_route_every_slot` asserts it).
const MMQ_TOKENS: usize = 96;

/// Pinned: the BM=64 tile, never wide.
const XP: &[(&str, &str)] = &[
    ("moe_mmq.bm32_max_avg_rows", "0"),
    ("moe_mmq.wide_bn_max_k", "0"),
    ("moe_mmq.wide_bn_small_tile", "false"),
];
/// Pinned: the BM=32 tile, never wide.
const XP32: &[(&str, &str)] = &[
    ("moe_mmq.bm32_max_avg_rows", "256"),
    ("moe_mmq.wide_bn_max_k", "0"),
    ("moe_mmq.wide_bn_small_tile", "false"),
];
/// Pinned: the BM=64 tile, wide (BN=128).
const XP128: &[(&str, &str)] = &[
    ("moe_mmq.bm32_max_avg_rows", "0"),
    ("moe_mmq.wide_bn_max_k", "4096"),
    ("moe_mmq.wide_bn_small_tile", "false"),
];
/// Pinned: the BM=32 tile, wide.
const XP32W: &[(&str, &str)] = &[
    ("moe_mmq.bm32_max_avg_rows", "256"),
    ("moe_mmq.wide_bn_max_k", "0"),
    ("moe_mmq.wide_bn_small_tile", "true"),
];

/// One expert GEMM case: the bank's format, the tokens routed, the output width, the outlier
/// build or not, the pinned tile and the stem it must dispatch.
#[derive(Clone, Copy, Debug)]
struct Mmq {
    dtype: DType,
    tokens: usize,
    n: usize,
    hi: bool,
    tune: &'static [(&'static str, &'static str)],
    stem: &'static str,
}

/// Each token's two experts, drawn so the experts' row counts differ: the slots' experts in
/// expert order, the bucket counts and offsets, and each slot's token.
fn routing(tokens: usize, seed: u64) -> (Vec<usize>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut rng = Lcg::new(seed);
    let mut pick: Vec<[usize; 2]> = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        // Skewed toward the low experts, so some segments span more than one row tile.
        let a = ((rng.bits() % 64) as f64).sqrt() as usize % MMQ_EXPERTS;
        let mut b = (rng.bits() % MMQ_EXPERTS as u64) as usize;
        if b == a {
            b = (a + 1) % MMQ_EXPERTS;
        }
        pick.push([a, b]);
    }
    let (mut slot_expert, mut slot_token) = (Vec::new(), Vec::new());
    let (mut counts, mut offsets) = (vec![0u32; MMQ_EXPERTS], vec![0u32; MMQ_EXPERTS]);
    for e in 0..MMQ_EXPERTS {
        offsets[e] = slot_token.len() as u32;
        for (t, p) in pick.iter().enumerate() {
            if p.contains(&e) {
                slot_expert.push(e);
                slot_token.push(t as u32);
            }
        }
        counts[e] = slot_token.len() as u32 - offsets[e];
    }
    (slot_expert, counts, offsets, slot_token)
}

/// One expert GEMM run: the GPU's output and its reference, `mag`, per-output bound `k` and host
/// evaluations; how many blocks split; and the f64 products over the unquantized activations the
/// expert measurement reads ([`measure_experts_hi`]). `drop_hres` hands the GEMM zeroed remainders
/// (the planted fault) while the reference keeps them.
struct MmqRun {
    got: Vec<f32>,
    want: Vec<f64>,
    mag: Vec<f64>,
    bound_k: Vec<usize>,
    /// The host evaluations in [`MMQ_FLOORS`]' models, [`MMQ_FLOOR`]'s first.
    floors: Floors,
    splits: usize,
    f32_ref: Vec<f64>,
    /// The f64 product over the activations other than the outliers (those of the run's
    /// magnitude): the part of each output the plain quantizer's block scale squeezes.
    rest_ref: Vec<f64>,
    /// The outliers' own terms, at the value the stored row represents each by.
    outlier_term: Vec<f64>,
    /// The slots of tokens 0 and 1, which carry the outlier blocks.
    outlier_slot: Vec<bool>,
}

fn mmq_run(be: &VulkanBackend, c: &Mmq, magnitude: f32, drop_hres: bool) -> Result<MmqRun, String> {
    let (k, n) = (MMQ_K, c.n);
    let nblk = k / BLOCK;
    let seed = c.tokens as u64 * 31 + n as u64 + ((c.dtype as u64) << 20);
    let (slot_expert, counts, offsets, slot_token) = routing(c.tokens, seed);
    let slots = slot_token.len();
    let x = outlier_rows(c.tokens, k, seed ^ 0x0b5, magnitude);
    let wbytes = weight_bytes(c.dtype, MMQ_EXPERTS * n * k, seed as u32 ^ 0x77);
    let wblocks = decode(c.dtype, &wbytes);
    let bx = up_f32(be, &x, BufferUsage::Activations);
    let bt = up_u32(be, &slot_token);
    let bufs = quant_bufs(be, slots, k);
    record(be, |rec| {
        rec.quant_q8_gather_with(
            bx.as_ref(),
            bt.as_ref(),
            bufs[0].as_ref(),
            bufs[1].as_ref(),
            bufs[2].as_ref(),
            c.hi.then_some(bufs[3].as_ref()),
            slots,
            k,
        );
        Ok(())
    })?;
    let q = stored(be, &bufs, slots, k, c.hi);
    let zeroed = drop_hres.then(|| zeros(be, (slots.div_ceil(64) * 64 + 64) * nblk * 8));
    let hres = zeroed.as_ref().unwrap_or(&bufs[3]);
    let bw = up(be, &tensor_bytes(&[], &wbytes), BufferUsage::Weights);
    let (bc, bo) = (up_u32(be, &counts), up_u32(be, &offsets));
    let out = zeros(be, (slots.div_ceil(64) * 64 + 64) * n * 4);
    let min = has_min(c.dtype);
    record(be, |rec| {
        rec.matmul_mmq_experts_with(
            c.dtype,
            "expert_gateup",
            bufs[0].as_ref(),
            bufs[1].as_ref(),
            min.then_some(bufs[2].as_ref()),
            c.hi.then_some(hres.as_ref()),
            bw.as_ref(),
            0,
            n * k,
            bc.as_ref(),
            bo.as_ref(),
            out.as_ref(),
            c.tokens,
            k,
            n,
            MMQ_EXPERTS,
            MMQ_USED,
        );
        Ok(())
    })?;
    let got = down_f32(be, out.as_ref(), slots * n);
    let two = halves(c.dtype);
    let mut r = MmqRun {
        got,
        want: Vec::new(),
        mag: Vec::new(),
        bound_k: Vec::new(),
        floors: MMQ_FLOORS.iter().map(|f| (f.name(), Vec::new())).collect(),
        splits: 0,
        f32_ref: Vec::new(),
        rest_ref: Vec::new(),
        outlier_term: Vec::new(),
        outlier_slot: slot_token.iter().map(|&t| t < 2).collect(),
    };
    let per_block = if two { 2 } else { 1 } + usize::from(min);
    for s in 0..slots {
        let e = slot_expert[s];
        let xr = &x[slot_token[s] as usize * k..][..k];
        let split: Vec<Option<[f32; 2]>> = (0..nblk)
            .map(|b| {
                let bits = q.dact[s * nblk + b];
                (c.hi && bits & 0x8000 != 0).then_some(q.hres[s * nblk + b])
            })
            .collect();
        r.splits += split.iter().flatten().count();
        for o in 0..n {
            let w: &[WBlock] = &wblocks[(e * n + o) * nblk..][..nblk];
            let (mut want, mut mag, mut leaves) = (0f64, 0f64, 0usize);
            let mut acc = [0f32; MMQ_FLOORS.len()];
            let (mut fref, mut rest, mut oterm) = (0f64, 0f64, 0f64);
            for (b, wb) in w.iter().enumerate() {
                let codes = &q.codes[s * k + b * BLOCK..][..BLOCK];
                let half = |h: usize| -> i32 {
                    (h * 16..h * 16 + 16)
                        .map(|i| i32::from(codes[i]) * i32::from(wb.q[i]))
                        .sum()
                };
                let da = f16::from_bits(q.dact[s * nblk + b] & 0x7fff).to_f32();
                let sa = if min {
                    f16::from_bits(q.sact[s * nblk + b]).to_f32()
                } else {
                    0.0
                };
                let t = BlockTerm {
                    da,
                    sa,
                    s: wb.s,
                    m: wb.m,
                    i: [half(0), half(1)],
                };
                let p = |h: usize| f64::from(t.da) * f64::from(t.s[h]) * f64::from(t.i[h]);
                let mn = f64::from(t.m) * f64::from(t.sa);
                want += p(0) + p(1) - mn;
                mag += if two {
                    p(0).abs() + p(1).abs()
                } else {
                    (p(0) + p(1)).abs()
                } + mn.abs();
                leaves += per_block;
                for (a, f) in acc.iter_mut().zip(MMQ_FLOORS) {
                    *a = f.block(*a, &t, two, min);
                }
                if let Some([h, lane]) = split[b] {
                    let lane = lane as usize;
                    let (h64, q64) = (f64::from(h), f64::from(wb.q[lane]));
                    if two {
                        // `h · (dl · q6)`: one product leaf.
                        let leaf = h64 * f64::from(wb.s[lane / 16]) * q64;
                        want += leaf;
                        mag += leaf.abs();
                        leaves += 1;
                    } else {
                        // `h · (dl · q4 − m)`: the source leaves whether `dl · q4` is rounded
                        // before `m` is taken to the compiler, so the leaf is two, `h·dl·q4` and
                        // `h·m`, each counted at its own size, which bounds it either way.
                        let (sq, m) = (h64 * f64::from(wb.s[0]) * q64, h64 * f64::from(wb.m));
                        want += sq - m;
                        mag += sq.abs() + m.abs();
                        leaves += 2;
                    }
                    if h != 0.0 {
                        for (a, f) in acc.iter_mut().zip(MMQ_FLOORS) {
                            *a = f.remainder(*a, h, wb, lane, two);
                        }
                    }
                }
                for (i, &xv) in xr[b * BLOCK..(b + 1) * BLOCK].iter().enumerate() {
                    let wv = f64::from(wb.s[if two { i / 16 } else { 0 }]) * f64::from(wb.q[i])
                        - f64::from(wb.m);
                    fref += f64::from(xv) * wv;
                    if xv.abs() == magnitude {
                        // The outlier's own term, at the value the stored row represents it by:
                        // its code times the scale, plus the remainder where the block split.
                        let rem = split[b]
                            .filter(|[_, l]| *l as usize == i)
                            .map_or(0.0, |[h, _]| h);
                        let deq = f64::from(da) * f64::from(codes[i]) + f64::from(rem);
                        oterm += deq * wv;
                    } else {
                        rest += f64::from(xv) * wv;
                    }
                }
            }
            r.want.push(want);
            r.mag.push(mag);
            r.bound_k.push(leaves - 1 + INT8_LEAF_MULTIPLIES);
            for ((_, host), a) in r.floors.iter_mut().zip(acc) {
                host.push(a);
            }
            r.f32_ref.push(fref);
            r.rest_ref.push(rest);
            r.outlier_term.push(oterm);
        }
    }
    let adopted = r
        .floors
        .iter()
        .position(|(name, _)| *name == MMQ_FLOOR.name())
        .expect("the adopted floor is a candidate");
    r.floors.swap(0, adopted);
    Ok(r)
}

/// The models of an expert GEMM's order the floor is taken in. The `_xp` builds write each block's
/// term as `acc += dval·dl·float(qsum)` (Q6_K: each half; Q4_K: `acc += dval·dl·float(qsum) −
/// mm·sval`), then a split block's remainder as `acc += h·(dl·q4 − mm)` (Q6_K: `acc += h·(dl·q6)`).
/// Vulkan lets a driver contract any `a·b + c` there into an fma or not, and the int8 cases found
/// RADV associating Q4_K's term other than as written (`order::Term::ScaledThenMinusMin`), so a
/// model is a Q4_K term form ([`Q4kTerm`]), whether the formats without a minimum fuse `acc + x·q`,
/// and a remainder form ([`Remainder`]). With `x = dval·dl` and `qs = float(qsum)`, [`MMQ_FLOORS`]
/// covers exactly: each term form once, its remainder fully fused ([`Remainder::BothFused`]) where
/// `dot_fused` is set and written ([`Remainder::Written`]) where it is not, then the adopted term
/// form with each of the other three remainder forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MmqFloor {
    name: &'static str,
    term: Q4kTerm,
    /// Whether `acc + x·q` (Q4_0, Q8_0, each Q6_K half) is fused.
    dot_fused: bool,
    remainder: Remainder,
}

/// The forms of Q4_K's `acc += x·qs − mm·sval`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q4kTerm {
    /// `acc + (x·qs − mm·sval)`, every product rounded: as written.
    Written,
    /// `acc + fma(x, qs, −(mm·sval))`.
    DotFused,
    /// `acc + fma(−mm, sval, x·qs)`.
    MinFused,
    /// `(acc + x·qs) − mm·sval`: the minimum taken after, nothing fused.
    MinAfter,
    /// `fma(x, qs, acc) − mm·sval`.
    MinAfterDotFused,
    /// `fma(−mm, sval, acc + x·qs)`.
    MinAfterMinFused,
    /// `fma(−mm, sval, fma(x, qs, acc))`.
    MinAfterBothFused,
}

/// The forms of the remainder's `acc += h·(dl·q4 − mm)` (Q6_K: `acc += h·(dl·q6)`, where only
/// the outer add can fuse).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Remainder {
    /// `acc + h·(dl·q4 − mm)`.
    Written,
    /// `acc + h·fma(dl, q4, −mm)`.
    InnerFused,
    /// `fma(h, dl·q4 − mm, acc)`.
    OuterFused,
    /// `fma(h, fma(dl, q4, −mm), acc)`.
    BothFused,
}

const fn floor(
    name: &'static str,
    term: Q4kTerm,
    dot_fused: bool,
    remainder: Remainder,
) -> MmqFloor {
    MmqFloor {
        name,
        term,
        dot_fused,
        remainder,
    }
}

/// The expert GEMMs' floor: `measure_reduction_orders` finds RADV's output equal to it bit for
/// bit on both devices.
const MMQ_FLOOR: MmqFloor = floor(
    "fma-contracted, min after",
    Q4kTerm::MinAfterBothFused,
    true,
    Remainder::BothFused,
);

/// Every candidate, in the order the measurement prints them.
const MMQ_FLOORS: [MmqFloor; 10] = [
    floor(WRITTEN, Q4kTerm::Written, false, Remainder::Written),
    floor(FUSED, Q4kTerm::DotFused, true, Remainder::BothFused),
    floor("min fused", Q4kTerm::MinFused, false, Remainder::Written),
    floor("min after", Q4kTerm::MinAfter, false, Remainder::Written),
    floor(
        "min after, dot fused",
        Q4kTerm::MinAfterDotFused,
        true,
        Remainder::BothFused,
    ),
    floor(
        "min after, min fused",
        Q4kTerm::MinAfterMinFused,
        false,
        Remainder::Written,
    ),
    MMQ_FLOOR,
    floor(
        "fma-contracted, min after, remainder inner fused",
        Q4kTerm::MinAfterBothFused,
        true,
        Remainder::InnerFused,
    ),
    floor(
        "fma-contracted, min after, remainder outer fused",
        Q4kTerm::MinAfterBothFused,
        true,
        Remainder::OuterFused,
    ),
    floor(
        "fma-contracted, min after, remainder written",
        Q4kTerm::MinAfterBothFused,
        true,
        Remainder::Written,
    ),
];

impl MmqFloor {
    fn name(self) -> &'static str {
        self.name
    }

    /// `acc` plus block term `t`, as this model forms it.
    fn block(self, acc: f32, t: &BlockTerm, two: bool, min: bool) -> f32 {
        let dot = |acc: f32, x: f32, q: f32| {
            if self.dot_fused {
                x.mul_add(q, acc)
            } else {
                acc + x * q
            }
        };
        if two {
            let mut acc = acc;
            for h in 0..2 {
                acc = dot(acc, t.da * t.s[h], t.i[h] as f32);
            }
            return acc;
        }
        let (x, qs) = (t.da * t.s[0], (t.i[0] + t.i[1]) as f32);
        if !min {
            return dot(acc, x, qs);
        }
        let (m, sa) = (t.m, t.sa);
        match self.term {
            Q4kTerm::Written => acc + (x * qs - m * sa),
            Q4kTerm::DotFused => acc + x.mul_add(qs, -(m * sa)),
            Q4kTerm::MinFused => acc + (-m).mul_add(sa, x * qs),
            Q4kTerm::MinAfter => (acc + x * qs) - m * sa,
            Q4kTerm::MinAfterDotFused => x.mul_add(qs, acc) - m * sa,
            Q4kTerm::MinAfterMinFused => (-m).mul_add(sa, acc + x * qs),
            Q4kTerm::MinAfterBothFused => (-m).mul_add(sa, x.mul_add(qs, acc)),
        }
    }

    /// `acc` plus remainder `h` times the weight element at `lane`, as this model forms it.
    fn remainder(self, acc: f32, h: f32, wb: &WBlock, lane: usize, two: bool) -> f32 {
        let q = f32::from(wb.q[lane]);
        let inner_fused = matches!(self.remainder, Remainder::InnerFused | Remainder::BothFused);
        let outer_fused = matches!(self.remainder, Remainder::OuterFused | Remainder::BothFused);
        let wel = if two {
            wb.s[lane / 16] * q
        } else if inner_fused {
            wb.s[0].mul_add(q, -wb.m)
        } else {
            wb.s[0] * q - wb.m
        };
        if outer_fused {
            h.mul_add(wel, acc)
        } else {
            acc + h * wel
        }
    }
}

/// A run's score: each output's bound `2·γ(k_i)·mag_i` and the floor's RMS.
fn mmq_score(r: &MmqRun) -> Score {
    let (bounds, zero) = mmq_bounds(r);
    let host = bound::score_each(&r.floors[0].1, &r.want, &r.mag, &bounds, &zero);
    assert!(
        host.worst_ratio <= 1.0,
        "the host's own evaluation is outside the bound: {host}"
    );
    bound::score_each(&r.got, &r.want, &r.mag, &bounds, &zero).with_floor(host.rms_ratio)
}

/// Each output's bound `2·γ(k_i)·mag_i`, and the zero slack beside it.
fn mmq_bounds(r: &MmqRun) -> (Vec<f64>, Vec<f64>) {
    let bounds = r
        .bound_k
        .iter()
        .zip(&r.mag)
        .map(|(&k, m)| bound::BOUND_FACTOR * bound::gamma(k) * m)
        .collect();
    (bounds, vec![0.0; r.got.len()])
}

fn mmq_cases() -> Vec<Mmq> {
    let case = |dtype, tokens, n, hi, tune, stem| Mmq {
        dtype,
        tokens,
        n,
        hi,
        tune,
        stem,
    };
    let t = MMQ_TOKENS;
    vec![
        case(DType::Q4_0, t, 64, false, XP, "native_gemm_mmq_q4_0_xp"),
        case(DType::Q4_0, t, 64, false, XP32, "native_gemm_mmq_q4_0_xp32"),
        case(DType::Q8_0, t, 128, false, XP, "native_gemm_mmq_q8_0_xp"),
        case(DType::Q8_0, t, 64, false, XP32, "native_gemm_mmq_q8_0_xp32"),
        case(DType::Q4K, t, 64, false, XP, "native_gemm_mmq_q4k_xp"),
        case(DType::Q4K, t, 64, false, XP32, "native_gemm_mmq_q4k_xp32"),
        case(
            DType::Q4K,
            t,
            128,
            false,
            XP128,
            "native_gemm_mmq_q4k_xp128",
        ),
        case(
            DType::Q4K,
            t,
            128,
            false,
            XP32W,
            "native_gemm_mmq_q4k_xp32w",
        ),
        case(DType::Q4K, t, 64, true, XP, "native_gemm_mmq_q4k_xp_hi"),
        case(DType::Q4K, t, 64, true, XP32, "native_gemm_mmq_q4k_xp32_hi"),
        case(
            DType::Q4K,
            t,
            128,
            true,
            XP128,
            "native_gemm_mmq_q4k_xp128_hi",
        ),
        case(
            DType::Q4K,
            t,
            128,
            true,
            XP32W,
            "native_gemm_mmq_q4k_xp32w_hi",
        ),
        case(DType::Q6K, t, 64, false, XP, "native_gemm_mmq_q6k_xp"),
        case(DType::Q6K, t, 64, false, XP32, "native_gemm_mmq_q6k_xp32"),
        case(
            DType::Q6K,
            t,
            128,
            false,
            XP128,
            "native_gemm_mmq_q6k_xp128",
        ),
        case(
            DType::Q6K,
            t,
            128,
            false,
            XP32W,
            "native_gemm_mmq_q6k_xp32w",
        ),
        case(DType::Q6K, t, 64, true, XP, "native_gemm_mmq_q6k_xp_hi"),
        case(DType::Q6K, t, 64, true, XP32, "native_gemm_mmq_q6k_xp32_hi"),
        case(
            DType::Q6K,
            t,
            128,
            true,
            XP128,
            "native_gemm_mmq_q6k_xp128_hi",
        ),
        case(
            DType::Q6K,
            t,
            128,
            true,
            XP32W,
            "native_gemm_mmq_q6k_xp32w_hi",
        ),
    ]
}

fn mmq_case(c: Mmq) -> DirectCase {
    let quant = if c.hi {
        "quant_q8_gather_hi"
    } else {
        "quant_q8_gather"
    };
    DirectCase {
        family: "moe_mmq",
        label: format!("{:?} tokens={} k={MMQ_K} n={}", c.dtype, c.tokens, c.n),
        stems: vec![quant, c.stem],
        judged: c.stem,
        tune: c.tune,
        prec: Some(int8(if c.hi { Q8_OUTLIER } else { Q8_PLAIN })),
        run: Box::new(move |be| {
            let r = mmq_run(be, &c, OUTLIER, false)?;
            if c.hi && r.splits == 0 {
                return Err("no block split, so the remainder leaf never ran".into());
            }
            let (bounds, zero) = mmq_bounds(&r);
            let (others, fail) = conforming_floors(&r.floors, MMQ_FLOOR.name(), &|h| {
                bound::score_each(h, &r.want, &r.mag, &bounds, &zero).rms_ratio
            });
            Ok(Judged {
                score: Some(mmq_score(&r)),
                rms: true,
                fail,
                note: format!("{} split blocks; {others}", r.splits),
                order: order_figures(&r.got, &r.floors),
            })
        }),
    }
}

// ─── the family ───────────────────────────────────────────────────────────────────────────────

fn cases() -> Vec<DirectCase> {
    mmq_cases().into_iter().map(mmq_case).collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_mmq_matches_its_emulation() {
    run_direct_family("moe_mmq", cases());
}

/// MEASUREMENT: the expert GEMMs against their floors' order models, bit for bit
/// ([`measure_direct_orders`]). Called by `measure_reduction_orders`.
pub(super) fn measure_mmq_orders() {
    measure_direct_orders("moe_mmq", cases());
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// An expert GEMM that drops the outliers' remainders: the outlier build run on zeroed
/// remainders, scored against the reference that keeps them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_outlier_remainder_exceeds_the_bound() {
    let c = mmq_cases()
        .into_iter()
        .find(|c| c.stem == "native_gemm_mmq_q4k_xp_hi")
        .unwrap();
    let Some(be) = super::elementwise::backend(c.tune) else {
        say!("SKIPPED the planted dropped remainder: no Vulkan device");
        return;
    };
    let r = mmq_run(&be, &c, OUTLIER, true).unwrap();
    assert!(r.splits > 0);
    let s = mmq_score(&r);
    let err = s
        .verdict()
        .expect_err("dropped remainders must exceed the bound");
    say!(
        "planted dropped remainder ({} split blocks), caught by {}: {err}",
        r.splits,
        super::elementwise::caught_by(&s)
    );
}

/// An outlier build's tag held to the plain quantizer's precision: the case's tag check refuses
/// it, so the check that a GEMM declares `int8(Q8_OUTLIER)` can fail.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_wrongly_expected_precision_is_refused() {
    let c = mmq_cases()
        .into_iter()
        .find(|c| c.stem == "native_gemm_mmq_q4k_xp_hi")
        .unwrap();
    let mut case = mmq_case(c);
    case.prec = Some(int8(Q8_PLAIN));
    let Some((result, _)) = super::direct::run_direct(&case) else {
        say!("SKIPPED the wrongly expected precision: no Vulkan device");
        return;
    };
    let err = result
        .err()
        .expect("an outlier build expected as Q8_PLAIN must be refused");
    assert!(err.contains("declared"), "{err}");
    say!("planted wrong expected precision, caught by the tag check: {err}");
}

/// PROBE, never landed: with every token's activations equal, does an expert GEMM's output depend
/// on the row's place in its expert's run, and does the same dispatch repeat?
#[test]
#[ignore = "probe"]
fn probe_rows_do_not_depend_on_their_place() {
    for c in mmq_cases() {
        let Some(be) = super::elementwise::backend(c.tune) else {
            say!("SKIPPED: no Vulkan device");
            return;
        };
        let (k, n) = (MMQ_K, c.n);
        let nblk = k / BLOCK;
        let (_, counts, offsets, slot_token) = routing(c.tokens, 7);
        let slots = slot_token.len();
        let rows = outlier_rows(8, k, 11, OUTLIER);
        for (kind, src) in [("outlier", 0usize), ("ordinary", 5)] {
            let x: Vec<f32> = (0..c.tokens).flat_map(|_| rows[src * k..(src + 1) * k].to_vec()).collect();
            let bw = up(&be, &tensor_bytes(&[], &weight_bytes(c.dtype, MMQ_EXPERTS * n * k, 99)), BufferUsage::Weights);
            let bx = up_f32(&be, &x, BufferUsage::Activations);
            let bt = up_u32(&be, &slot_token);
            let bufs = quant_bufs(&be, slots, k);
            record(&be, |rec| {
                rec.quant_q8_gather_with(bx.as_ref(), bt.as_ref(), bufs[0].as_ref(), bufs[1].as_ref(), bufs[2].as_ref(), c.hi.then_some(bufs[3].as_ref()), slots, k);
                Ok(())
            })
            .unwrap();
            let q = stored(&be, &bufs, slots, k, c.hi);
            let codes_same = (0..slots).all(|s| q.codes[s * k..(s + 1) * k] == q.codes[..k] && q.dact[s * nblk..(s + 1) * nblk] == q.dact[..nblk]);
            let (bc, bo) = (up_u32(&be, &counts), up_u32(&be, &offsets));
            let mut outs: Vec<Vec<f32>> = Vec::new();
            for _ in 0..3 {
                let out = zeros(&be, (slots.div_ceil(64) * 64 + 64) * n * 4);
                record(&be, |rec| {
                    rec.matmul_mmq_experts_with(
                        c.dtype, "expert_gateup", bufs[0].as_ref(), bufs[1].as_ref(),
                        has_min(c.dtype).then_some(bufs[2].as_ref()), c.hi.then_some(bufs[3].as_ref()),
                        bw.as_ref(), 0, n * k, bc.as_ref(), bo.as_ref(), out.as_ref(),
                        c.tokens, k, n, MMQ_EXPERTS, MMQ_USED,
                    );
                    Ok(())
                })
                .unwrap();
                outs.push(down_f32(&be, out.as_ref(), slots * n));
            }
            let repeats = outs.iter().all(|o| o.iter().zip(&outs[0]).all(|(a, b)| a.to_bits() == b.to_bits()));
            let got = &outs[0];
            let mut places: std::collections::BTreeMap<u32, usize> = Default::default();
            let (mut worst, mut top) = (0f32, 0f32);
            for e in 0..MMQ_EXPERTS {
                let o = offsets[e] as usize;
                for r in 1..counts[e] {
                    let s = o + r as usize;
                    let d = (0..n).filter(|&i| got[s * n + i].to_bits() != got[o * n + i].to_bits()).count();
                    for i in 0..n {
                        worst = worst.max((got[s * n + i] - got[o * n + i]).abs());
                        top = top.max(got[o * n + i].abs());
                    }
                    if d > 0 {
                        *places.entry(r).or_default() += d;
                    }
                }
            }
            say!("PROBE {} {kind}: codes equal {codes_same}, 3 dispatches equal {repeats}, counts {counts:?}, places unlike place 0: {} (worst {:.2e} of the largest) {:?}", c.stem, places.len(), worst / top, places);
        }
    }
}

// ─── the workaround measurements ───────────────────────────────────────────────────────────────

/// The RMS of `err` relative to the RMS of `reference`, over the entries `pick` keeps.
fn relative_rms(err: &[f64], reference: &[f64], pick: &dyn Fn(usize) -> bool) -> f64 {
    let (mut e2, mut r2) = (0f64, 0f64);
    for (i, (e, r)) in err.iter().zip(reference).enumerate() {
        if pick(i) {
            e2 += e * e;
            r2 += r * r;
        }
    }
    (e2 / r2).sqrt()
}

/// The two figures a measurement reads off a GEMM over int8 activations, each relative to an f64
/// product over the unquantized activations: the offset of the whole output, and the loss on the
/// rest of it, the output less each outlier's own term (taken at the value the quantized row
/// represents the outlier by) against the product over the other activations. The whole output's
/// offset hides the loss: the outlier's term dominates both it and its reference, while the plain
/// quantizer's block scale, set by the outlier, zeroes most of the block's other values.
fn outlier_offsets(
    got: &[f32],
    whole: &[f64],
    rest: &[f64],
    outlier_term: &[f64],
    pick: &dyn Fn(usize) -> bool,
) -> (f64, f64) {
    let err_whole: Vec<f64> = got
        .iter()
        .zip(whole)
        .map(|(&g, w)| f64::from(g) - w)
        .collect();
    let err_rest: Vec<f64> = got
        .iter()
        .zip(rest.iter().zip(outlier_term))
        .map(|(&g, (r, o))| f64::from(g) - o - r)
        .collect();
    (
        relative_rms(&err_whole, whole, pick),
        relative_rms(&err_rest, rest, pick),
    )
}

/// MEASUREMENT, `quant_q8.experts_hi`: the expert GEMMs with the plain and the
/// outlier quantizer, on activations with outlier blocks at each magnitude of [`OUTLIER_SWEEP`].
/// For each: the worst fraction of the GEMM's own bound and its RMS over the floor, and
/// [`outlier_offsets`] over every slot and over the outlier tokens' slots. The GEMM's own bound is
/// taken over the activations as its declared quantizer rounded them, so it cannot see what the
/// outlier quantizer is for; the offsets can. Gates only that every run passes its own bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_experts_hi() {
    for magnitude in OUTLIER_SWEEP {
        for (plain, hi) in [
            ("native_gemm_mmq_q4k_xp", "native_gemm_mmq_q4k_xp_hi"),
            ("native_gemm_mmq_q6k_xp", "native_gemm_mmq_q6k_xp_hi"),
        ] {
            for stem in [plain, hi] {
                let c = mmq_cases().into_iter().find(|c| c.stem == stem).unwrap();
                let Some(be) = super::elementwise::backend(c.tune) else {
                    say!("SKIPPED experts_hi: no Vulkan device");
                    return;
                };
                let r = mmq_run(&be, &c, magnitude, false).unwrap();
                let s = mmq_score(&r);
                let slot = |i: usize| i / c.n;
                let (all, _) =
                    outlier_offsets(&r.got, &r.f32_ref, &r.rest_ref, &r.outlier_term, &|_| true);
                let (whole, rest) =
                    outlier_offsets(&r.got, &r.f32_ref, &r.rest_ref, &r.outlier_term, &|i| {
                        r.outlier_slot[slot(i)]
                    });
                say!(
                    "experts_hi outlier {magnitude} {stem:<30} on {}: worst {:.4} of its bound, \
                     RMS {:.3}x its floor; offset from f32 activations {all:.3e} over all slots; \
                     over the outlier tokens' slots {whole:.3e} whole, {rest:.3e} on the rest \
                     ({} split blocks)",
                    super::elementwise::device_of(&be),
                    s.worst_ratio,
                    s.rms_over_floor(),
                    r.splits
                );
                s.verdict().unwrap_or_else(|why| panic!("{stem}: {why}"));
            }
        }
    }
}

/// MEASUREMENT, `mmv_mw.moe_float`: the one-row int8 GEMV (`native_mmv_mrow`,
/// the int8 families' kernel, through the plain quantizer as production runs it) on a row with
/// outlier blocks at each magnitude of [`OUTLIER_SWEEP`]: the worst fraction of its own bound, its
/// RMS over the floor, and [`outlier_offsets`]. A worst case, not a typical decode row: the
/// outliers are those of a first token, which a decode GEMV meets only in prefill-like positions.
/// The f32 GEMV the workaround routes to has no case of its own
/// (docs/backlog/per-kernel-gemv-gemm-cases.md). Gates only that the int8 GEMV passes its own
/// bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_moe_float() {
    for magnitude in OUTLIER_SWEEP {
        for dtype in [DType::Q8_0, DType::Q4_0, DType::Q6K] {
            for k in [1024usize, 4096] {
                let n = MMV_N;
                let epb = infr_gguf::block_layout(dtype).0;
                let seed = k as u64 ^ ((dtype as u64) << 16);
                let x = outlier_rows(1, k, seed, magnitude);
                let prefix = weight_bytes(dtype, epb, 3);
                let rows = weight_bytes(dtype, n * k, seed as u32);
                let wb = decode(dtype, &rows);
                let op = LinearRun {
                    dtype,
                    m: 1,
                    k,
                    n,
                    w_off: epb,
                    no_coopmat: false,
                    tune: MMV_TUNE,
                };
                let Some(r) = run_linear(&op, &x, &tensor_bytes(&prefix, &rows)) else {
                    say!("SKIPPED moe_float: no Vulkan device");
                    return;
                };
                if !r.i8_dot {
                    say!("SKIPPED moe_float on {}: no accelerated int8 dot", r.device);
                    return;
                }
                let stem = mmv_stem(dtype, k, 1);
                let (prec, _) = check_dispatch(&r.tags, stem).unwrap();
                let e = evaluate(&prec, int8_order_of(stem), dtype, &x, &wb, (1, k, n)).unwrap();
                let host = bound::score(&e.host, &e.want, &e.mag, e.bound_k, &|_| 0.0);
                let s = bound::score(&r.got, &e.want, &e.mag, e.bound_k, &|_| 0.0)
                    .with_floor(host.rms_ratio);
                // The plain quantizer's view of each outlier (`evaluate` refused any other).
                let q = emulate::quantize(Q8_PLAIN, &x).expect("an emulated quantizer");
                let nb = k / BLOCK;
                let (mut whole, mut rest, mut oterm) = (Vec::new(), Vec::new(), Vec::new());
                for o in 0..n {
                    let w = &wb[o * nb..(o + 1) * nb];
                    let (mut f, mut fr, mut ot) = (0f64, 0f64, 0f64);
                    for (i, &xv) in x.iter().enumerate() {
                        let b = &w[i / BLOCK];
                        let j = i % BLOCK;
                        let sc = b.s[if halves(dtype) { j / 16 } else { 0 }];
                        let wv = f64::from(sc) * f64::from(b.q[j]) - f64::from(b.m);
                        f += f64::from(xv) * wv;
                        if xv.abs() == magnitude {
                            let deq = f64::from(q.dact[i / BLOCK]) * f64::from(q.codes[i]);
                            ot += deq * wv;
                        } else {
                            fr += f64::from(xv) * wv;
                        }
                    }
                    whole.push(f);
                    rest.push(fr);
                    oterm.push(ot);
                }
                let (all, on_rest) = outlier_offsets(&r.got, &whole, &rest, &oterm, &|_| true);
                say!(
                    "moe_float outlier {magnitude} {stem:<36} {dtype:?} k={k} on {}: worst {:.4} \
                     of its bound, RMS {:.3}x its floor; offset from f32 activations {all:.3e} \
                     whole, {on_rest:.3e} on the rest",
                    r.device,
                    s.worst_ratio,
                    s.rms_over_floor(),
                );
                s.verdict().unwrap_or_else(|why| panic!("{stem}: {why}"));
            }
        }
    }
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// Every stem the expert GEMM cases expect is built, and the routing's rows, counts and offsets
/// agree, with a segment past one BM=32 tile.
#[test]
fn the_expert_gemm_cases_name_their_orders_and_route_every_slot() {
    for c in mmq_cases() {
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&c.stem),
            "{}",
            c.stem
        );
        let (experts, counts, offsets, tokens) = routing(c.tokens, 1);
        assert_eq!(experts.len(), c.tokens * MMQ_USED);
        assert_eq!(tokens.len(), experts.len());
        let total: u32 = counts.iter().sum();
        assert_eq!(total as usize, experts.len());
        assert!(
            counts.iter().any(|&n| n > 32),
            "a segment spans more than one BM=32 tile"
        );
        for e in 0..MMQ_EXPERTS {
            assert!(
                experts[offsets[e] as usize..][..counts[e] as usize]
                    .iter()
                    .all(|&x| x == e)
            );
        }
    }
}
