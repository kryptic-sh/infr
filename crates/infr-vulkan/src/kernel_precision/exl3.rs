//! The EXL3 trellis families of the per-kernel GPU harness. EXL3 multiplies in the
//! rotated basis: `Hadamard(forward, suh)`, the `Linear` on the rotated weight `W_hat`, then
//! `Hadamard(inverse, svh / 128)`. One row runs the trellis GEMV (`exl3_mmv_*`), 2 to
//! `EXL3_MROW_MAX` rows its multi-row build (`exl3_mmv_mrow_*`), and more rows dequantize `W_hat`
//! once (`exl3_dequant_*`) and take the f16-weight GEMM the weight would take as an F16 one
//! (`native_gemm_fma_f16`, or with `exl3.prefill_coopmat` on the cooperative-matrix tile): that
//! GEMM is the `float_gemm_fma` and `float_gemm_coopmat` case, so only its inputs are EXL3's.
//!
//! **The dequant is exact.** Each element of `W_hat` is a 16-bit window of the tile's bit ring
//! (integer shifts), hashed through the 3inst codebook (integer multiply, add, mask and xor), and
//! the sum of the two f16 halves of the result rounded to f16 once: integer arithmetic and one
//! correctly rounded operation. So every build (`_t2`, `_t4`, `_t8`, the tiles per workgroup) is
//! held to `infr_gguf::exl3::dequant_exl3_rotated`, bit for bit, at several bit widths. That is
//! the spec's exactness, not a model of an order.
//!
//! **The workaround's measurement** ([`measure_exl3_prefill_coopmat`]): `exl3.prefill_coopmat` (off
//! by default) keeps EXL3's prefill off the f16-operand coopmat GEMM, which rounds the activations
//! to f16 where the fma GEMM keeps them f32: a change of declared data type. The measurement runs
//! both GEMMs on what EXL3 hands them, `W_hat` from the host decoder and rotated activations with
//! an outlier, each against the float cases' bound for the kernel that ran (the floor
//! `Order::CoopmatRdna3` on the RX 7900 XTX), and, since that bound is taken over the operands as
//! the kernel's descriptor rounds them and so cannot see the f16 rounding, each leg's offset from
//! one reference: the f64 product over the f32 activations.
//!
//! **The trellis GEMV** (`exl3_mmv_w*`, and `exl3_mmv_had_w*` with the forward rotation folded in)
//! writes one plane of `out_f` per k range, each judged on its own against the f64 dot over the
//! range: `BOUND_FACTOR·γ(n)·Σ|w·x|` for its `n` products ([`Bounded::sum`]), plus, after the
//! folded rotation, each activation's own error through `suh` and the butterflies. The floor is the
//! shader's order (four lanes per column each `fma`-ing their rows tile by tile, then
//! `((l0 + l1) + l2) + l3`) with the `fma` kept fused, `MMV_FLOOR`; the other candidates of
//! [`MMV_ORDERS`] (each accumulator's `fma` fused or not, and the lane sum reassociated two ways)
//! are checked to stay within the RMS multiple of it.
//!
//! **The Hadamard kernels** (`hadamard_s128`, `hadamard`, and `exl3_reduce_had`, which sums the
//! GEMV's planes, rotates each 128-block back and multiplies by `svh`) are adds, subtracts and one
//! multiply each, every one rounded once: the bound is that chain's. `exl3_reduce_had` is held
//! against the planes the GPU wrote, so its case sees its own rounding only. None has a product
//! that feeds an add in one expression, and each butterfly is one add or subtract, so the
//! transforms' floor is the one conforming order. So is `exl3_reduce_had`'s at one or two planes;
//! past two, its reassociated plane sums ([`PLANE_SUMS`]) are checked to stay within the RMS
//! multiple of the in-order floor.
//!
//! **Planted faults**: the dequant decoded at the wrong bit width disagrees with the GPU; copies of
//! `exl3_mmv_w1` and of the folded `exl3_mmv_had_w1` that accumulate in f16 exceed the bound (the
//! precision-class plants); a forward Hadamard scored as the inverse exceeds the bound.

use super::direct::{
    DirectCase, Judged, down, down_f32, measure_direct_orders, record, run_direct_cases,
    run_direct_family, run_direct_on, up, up_f32, zeros,
};
use super::elementwise::Bounded;
use super::moe::{
    FUSED, Floors, ORDINARY_MAX, OUTLIER, OUTLIER_SWEEP, WRITTEN, bounded_score, conforming_floors,
    order_figures,
};
use super::{Case, Inputs, LONG_K, Lcg, expected_stem, run, score_run};
use crate::precision::F32_LINEAR;
use half::f16;
use infr_core::backend::BufferUsage;
use infr_core::tensor::DType;

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 4] = ["exl3_dequant", "exl3_mmv", "exl3_reduce_had", "hadamard"];

mod dequant;
mod gemv;
mod hadamard;

use dequant::{
    DEQUANT_IN, DEQUANT_OUT, dequant_case, host_what, judge_exact, run_dequant, trellis,
};
use gemv::{MMV_ORDERS, MMV_OUT, Mmv, PLANE_SUMS, mmv_case, mmvs, reduce_case, w_hat_f32};
use hadamard::{
    BLOCK, HADS, Had, Want, as_is, butterflies, had_case, judge_one_order, rotate, scaled,
};

fn cases() -> Vec<DirectCase> {
    let mut out = Vec::new();
    for tiles in [2, 4, 8] {
        for bits in [1, 2, 3, 4, 5, 8] {
            out.push(dequant_case(bits, tiles));
        }
    }
    out.extend(mmvs().into_iter().map(mmv_case));
    out.extend(mmvs().into_iter().filter(|c| c.rotated).map(reduce_case));
    out
}

fn had_cases(be: &crate::VulkanBackend, only_shuffle_blocks: bool) -> Vec<DirectCase> {
    HADS.into_iter()
        .filter(|&(_, _, block)| {
            !only_shuffle_blocks
                || block == crate::recorder::HADAMARD_S512_BLOCK
                || block == crate::recorder::HADAMARD_S1024_BLOCK
        })
        .flat_map(|(rows, n, block)| {
            [false, true].into_iter().map(move |inverse| {
                had_case(
                    Had {
                        rows,
                        n,
                        block,
                        inverse,
                    },
                    be,
                )
            })
        })
        .collect()
}

fn without_shuffle(mut be: crate::VulkanBackend) -> crate::VulkanBackend {
    std::sync::Arc::get_mut(&mut be.shared)
        .expect("nothing else holds a new backend's shared state")
        .subgroup_shuffle = false;
    be
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_dequant_matches_its_emulation() {
    run_direct_family("exl3_dequant", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_mmv_matches_its_emulation() {
    run_direct_family("exl3_mmv", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn exl3_reduce_had_matches_its_emulation() {
    run_direct_family("exl3_reduce_had", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn hadamard_matches_its_emulation() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"hadamard: no Vulkan device");
        return;
    };
    let device_cases = had_cases(&be, false);
    drop(be);
    run_direct_family("hadamard", device_cases);

    let wide = without_shuffle(
        super::elementwise::backend(&[]).expect("a second backend on the device that just opened"),
    );
    let wide_cases = had_cases(&wide, true);
    drop(wide);
    assert!(
        wide_cases.iter().all(|c| c.judged == "hadamard"),
        "without subgroup_shuffle every shuffle block must pick `hadamard`"
    );
    run_direct_cases("hadamard", &wide_cases, |case| {
        let wide = without_shuffle(super::elementwise::backend(case.tune)?);
        Some(run_direct_on(case, &wide))
    });
}

/// MEASUREMENT: the order figures of the GEMV and the Hadamard kernels (the dequant is exact and
/// has none).
pub(super) fn measure_exl3_orders() {
    let mut ordered: Vec<DirectCase> = cases()
        .into_iter()
        .filter(|c| c.family != "exl3_dequant")
        .collect();
    if let Some(be) = super::elementwise::backend(&[]) {
        ordered.extend(had_cases(&be, false));
    }
    measure_direct_orders("exl3", ordered);
}

/// `exl3_mmv.comp`'s accumulates, and the planted copy's, whose running sums clear their low 13
/// mantissa bits (keeping f16's ten) after every `fma`. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
const MMV_ACC_LINES: [(&str, &str); 2] = [
    (
        "acc0 = fma(w, xr[j & 3u], acc0);",
        "acc0 = uintBitsToFloat(floatBitsToUint(fma(w, xr[j & 3u], acc0)) & 0xFFFFE000u);",
    ),
    (
        "acc1 = fma(w, xr[j & 3u], acc1);",
        "acc1 = uintBitsToFloat(floatBitsToUint(fma(w, xr[j & 3u], acc1)) & 0xFFFFE000u);",
    ),
];

/// The precision-class plant: copies of `exl3_mmv_w1` and of the folded `exl3_mmv_had_w1` that
/// accumulate in f16, compiled by `glslc` from each build's own arguments, and the unedited
/// sources compiled the same way, all run on the same operands. The unedited kernels pass; the
/// copies fail the bound. The activations are ordinary, so the f16 sums stay finite.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_trellis_accumulate_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"the planted f16 trellis accumulate: no Vulkan device");
        return;
    };
    for (rotated, stem, planted_name) in [
        (false, "exl3_mmv_w1", "exl3_mmv_w1_f16_acc_planted"),
        (true, "exl3_mmv_had_w1", "exl3_mmv_had_w1_f16_acc_planted"),
    ] {
        let c = Mmv {
            in_f: 512,
            out_f: MMV_OUT,
            bits: 4,
            splits: 1,
            warps: 1,
            rotated,
            magnitude: ORDINARY_MAX,
        };
        assert_eq!(c.gemv_stem(), stem);
        let inp = c.inputs();
        let trellis_buf = up(&be, &inp.trellis, BufferUsage::Weights);
        let w_addr = trellis_buf
            .device_addr()
            .expect("BufferUsage::Weights has a BDA address");
        let mut push = [0u8; 24];
        for (i, v) in [
            c.in_f as u32,
            c.out_f as u32,
            c.bits as u32,
            c.splits as u32,
            w_addr as u32,
            (w_addr >> 32) as u32,
        ]
        .into_iter()
        .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        // The folded build reads `suh` before its output; at one split its one plane is the
        // GEMV's output either way. The trellis is read by BDA (`arena_lo`/`arena_hi`).
        let mut inputs: Vec<&[f32]> = vec![&inp.x];
        if rotated {
            inputs.push(&inp.suh);
        }
        let sg = crate::Recorder::native_sg_of(&be);
        let k_warps = (32 / sg).max(1);
        let params = crate::spec::KernelParams::multi(sg, k_warps);
        let effective_strips = ((params.sg * params.warps) / 32).max(1) as usize;
        let groups = (c.out_f / infr_gguf::exl3::TILE).div_ceil(effective_strips) as u32;
        let run = |name: &'static str, spv: &[u32]| {
            let kern = be.kernel_params(name, spv, inputs.len() + 1, 24, params);
            be.run_kernel(kern, &inputs, c.out_f, &push, groups)
                .expect("run the trellis GEMV")
        };
        let built = run(stem, &super::elementwise::edited(stem, &[]));
        c.judge_planes(&inp, &built)
            .verdict()
            .unwrap_or_else(|why| panic!("the unedited {stem} passes: {why}"));
        let planted = super::elementwise::edited(stem, &MMV_ACC_LINES);
        let got = run(planted_name, &planted);
        assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
        let err = c
            .judge_planes(&inp, &got)
            .verdict()
            .expect_err("an f16 accumulator must exceed the bound");
        say!("planted f16 trellis accumulate in {stem}, caught by the bound: {err}");
    }
}

/// A Hadamard transform run in the wrong direction: the GPU's forward transform scored against
/// the inverse one of the same operands (signs after the butterflies instead of before).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_rotation_direction_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"the planted rotation direction: no Vulkan device");
        return;
    };
    let h = Had {
        rows: 3,
        n: 384,
        block: BLOCK,
        inverse: false,
    };
    let (x, signs) = h.inputs();
    let got = h.run(&be, &x, &signs).unwrap();
    judge_one_order(&got, &h.want(&x, &signs, false))
        .verdict()
        .expect("the right direction passes");
    let err = judge_one_order(&got, &h.want(&x, &signs, true))
        .verdict()
        .expect_err("the other direction must exceed the bound");
    say!("planted wrong rotation direction, caught by the bound: {err}");
}

/// The dequant decoded at the wrong bit width: the GPU's 4-bit `W_hat` against the host's decode
/// of the same bytes at 2 bits (the geometry holds: twice the elements).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_wrong_trellis_width_disagrees_with_the_gpu() {
    let Some(be) = super::elementwise::backend(&[]) else {
        infr_testkit::note_skip(&"the planted trellis width: no Vulkan device");
        return;
    };
    let t = trellis(DEQUANT_IN, DEQUANT_OUT, 4, 5);
    let got = run_dequant(&be, &t, (DEQUANT_IN, DEQUANT_OUT, 4, 4)).unwrap();
    judge_exact(&got, &host_what(&t, DEQUANT_IN, DEQUANT_OUT, 4))
        .verdict()
        .expect("the right width matches");
    let wrong = host_what(&t, 2 * DEQUANT_IN, DEQUANT_OUT, 2);
    let err = judge_exact(&got, &wrong[..got.len()])
        .verdict()
        .expect_err("a wrong width must disagree");
    say!("planted wrong trellis width, caught: {err}");
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// `host` within `want`'s bound everywhere, or a panic naming `what`.
fn host_within(what: &str, host: &[f32], want: &[Bounded], mag: &[f64]) {
    let s = bounded_score(host, want, mag, &|_| 0.0, None);
    assert!(
        s.worst_ratio <= 1.0,
        "{what}: the host is outside the bound: {s}"
    );
}

/// Every candidate order's host evaluation sits inside the bound its case derives: the GEMV's
/// planes in each of [`MMV_ORDERS`] for every case of [`mmvs`], `exl3_reduce_had` on those planes
/// in each of [`PLANE_SUMS`], and every [`HADS`] transform both ways. A bound too tight for a
/// conforming order would fail here first.
#[test]
fn every_candidate_order_sits_inside_its_bound() {
    for c in mmvs() {
        let inp = c.inputs();
        let w_hat = w_hat_f32(&inp.trellis, c.in_f, c.out_f, c.bits);
        let (want, mag, floors) = c.planes(&w_hat, &c.x_hat(&inp));
        assert_eq!(floors.len(), MMV_ORDERS.len());
        for (name, host) in &floors {
            host_within(&format!("{} {name}", c.label()), host, &want, &mag);
        }
        if c.rotated {
            for (name, sum) in PLANE_SUMS {
                let w = c.reduce_want(&floors[0].1, &inp.svh, sum);
                let what = format!("{} reduce {name}", c.label());
                host_within(&what, &w.host, &w.bounded, &w.mag);
            }
        }
    }
    for (rows, n, block) in HADS {
        for inverse in [false, true] {
            let h = Had {
                rows,
                n,
                block,
                inverse,
            };
            let (x, signs) = h.inputs();
            let w = h.want(&x, &signs, inverse);
            let what = format!("hadamard rows={rows} n={n} block={block} inverse={inverse}");
            host_within(&what, &w.host, &w.bounded, &w.mag);
        }
    }
}

/// The butterflies are the Walsh-Hadamard matrix: applied twice they give `block` times the
/// input (`H·H = block·I`), checked on small integers, whose f64 sums are exact, at every block
/// [`HADS`] runs.
#[test]
fn the_butterflies_applied_twice_scale_by_the_block() {
    for (_, _, block) in HADS {
        let x: Vec<f32> = (0..2 * block).map(|i| (i % 7) as f32 - 3.0).collect();
        let twice = rotate(rotate(as_is(&x), block), block);
        for (i, b) in twice.bounded.iter().enumerate() {
            assert_eq!(
                b.v,
                block as f64 * f64::from(x[i]),
                "block={block} element {i}"
            );
        }
    }
}

// ─── the prefill GEMM's workaround ────────────────────────────────────────────────────────────

/// The column of row 0 that carries the planted outlier, before the rotation spreads it over its
/// block.
const OUTLIER_COLUMN: usize = 5;

/// The prefill rows the measurement runs.
const PREFILL_ROWS: usize = 64;

/// `m` rows of `k` activations rotated as EXL3's forward Hadamard leaves them: values over three
/// decades with signs, row 0 carrying one activation of `magnitude` (an invented first-token
/// outlier, as [`super::moe::OUTLIER`] is), each row times random signs and through the normalized
/// 128-block Walsh-Hadamard transform, in f64 then rounded once.
fn rotated(m: usize, k: usize, seed: u64, magnitude: f32) -> Vec<f32> {
    let mut rng = Lcg::new(seed);
    let mut x: Vec<f64> = (0..m * k)
        .map(|_| f64::from(rng.value(false, 3.0)) * if rng.bits() & 1 == 0 { 1.0 } else { -1.0 })
        .collect();
    x[OUTLIER_COLUMN] = f64::from(magnitude);
    for blk in x.chunks_mut(BLOCK) {
        butterflies(blk, |a, b| (a + b, a - b));
    }
    x.iter()
        .map(|v| (v / (BLOCK as f64).sqrt()) as f32)
        .collect()
}

/// MEASUREMENT, `exl3.prefill_coopmat`: the f16-weight GEMM EXL3's prefill takes,
/// on `W_hat` from the host decoder (2 and 4 bits) and rotated activations with an outlier at each
/// magnitude of [`OUTLIER_SWEEP`], on the cooperative-matrix tile (what the workaround avoids) and
/// on the fma tile (what it takes). Each leg is held to the float cases' bound for the kernel that
/// ran (the worst fraction of the bound and the RMS over its own order's floor,
/// `Order::CoopmatRdna3` on an RDNA3 device), and both report their offset from one reference, the
/// f64 product over the f32 activations, over all rows and over the outlier's row: the only figure
/// that sees the coopmat leg's f16 activations. A device without cooperative matrices prints the
/// coopmat leg as skipped. Gates only that every run passes its own bound.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_exl3_prefill_coopmat() {
    for magnitude in OUTLIER_SWEEP {
        for bits in [2usize, 4] {
            for k in [512usize, super::LONG_K] {
                if !prefill_legs(magnitude, bits, k) {
                    return;
                }
            }
        }
    }
}

/// Both legs of [`measure_exl3_prefill_coopmat`] at one shape; `false` where no device opens.
fn prefill_legs(magnitude: f32, bits: usize, k: usize) -> bool {
    let n = super::N;
    let t = trellis(k, n, bits, (bits * k) as u64);
    let what = infr_gguf::exl3::dequant_exl3_rotated(&t, k, n, bits).unwrap();
    // The Linear's weight is `[n, k]`: W_hat transposed.
    let wt: Vec<f16> = (0..n * k).map(|i| what[(i % k) * n + i / k]).collect();
    let inp = Inputs {
        x: rotated(PREFILL_ROWS, k, k as u64 + bits as u64, magnitude),
        w: wt.iter().map(|h| h.to_f32()).collect(),
        w_bytes: wt.iter().flat_map(|h| h.to_le_bytes()).collect(),
    };
    let reference: Vec<f64> = (0..PREFILL_ROWS * n)
        .map(|i| {
            let (row, col) = (i / n, i % n);
            inp.x[row * k..][..k]
                .iter()
                .zip(&inp.w[col * k..][..k])
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        })
        .collect();
    let offset = |got: &[f32], rows: usize| {
        let (mut e2, mut r2) = (0f64, 0f64);
        for (&g, &w) in got.iter().zip(&reference).take(rows * n) {
            e2 += (f64::from(g) - w).powi(2);
            r2 += w * w;
        }
        (e2 / r2).sqrt()
    };
    for no_coopmat in [false, true] {
        let case = Case {
            no_coopmat,
            ..Case::new(DType::F16, PREFILL_ROWS, k)
        };
        let Some(r) = run(&case, &inp.x, &inp.w_bytes) else {
            infr_testkit::note_skip(&"exl3.prefill_coopmat: no Vulkan device");
            return false;
        };
        if !no_coopmat && !r.coopmat {
            infr_testkit::note_skip(&format_args!(
                "exl3.prefill_coopmat's coopmat leg on {}: no cooperative matrices",
                r.device
            ));
            continue;
        }
        let expect = expected_stem(&case, r.coopmat);
        let (s, order) = score_run(&case, &r, &r.got, &inp, expect).unwrap();
        say!(
            "exl3.prefill_coopmat outlier {magnitude} bits={bits} k={k} {expect:<26} on {}: \
             worst {:.4} of its bound, RMS {:.3}x its floor ({order:?}); offset from the f32 \
             activations' product {:.3e} over all rows, {:.3e} over the outlier's row",
            r.device,
            s.worst_ratio,
            s.rms_over_floor(),
            offset(&r.got, PREFILL_ROWS),
            offset(&r.got, 1),
        );
        s.verdict()
            .unwrap_or_else(|why| panic!("bits={bits} k={k} {expect}: {why}"));
    }
    true
}
