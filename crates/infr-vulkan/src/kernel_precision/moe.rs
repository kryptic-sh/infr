//! The routed-expert (MoE) families of the per-kernel GPU harness: the router
//! (`moe_topk`), the weighted accumulate across experts (`moe_accumulate`, its per-expert-scaled
//! twin, the batched arm's `moe_scatter_reduce` and llama4's `moe_weight_scale`), the int8
//! activation quantizers, plain and outlier (`quant_q8`, `quant_q8_hi` and their gathering
//! builds), the biased builds of the router and the sums, `swiglu_oai_mul*`, and the batched arm's
//! expert GEMMs (`native_gemm_mmq_*_xp*`, plain and outlier). Each
//! case drives the recorder directly ([`super::direct`]), so a stage is judged on the inputs it
//! reads, not through the whole `Op::MoeFfn`.
//!
//! **The router.** `moe_topk` computes a selection score per expert, picks the top `n_used` in
//! slot order (highest score, the lowest id on an exact tie), and the selected experts' weights.
//! The reference evaluates every score and weight in f64 over the shader's formula with the
//! Vulkan spec's allowance per step ([`Bounded`]): `exp` at `3 + 2·|x|` ulp, `/` at 2.5, `log`
//! at 3 ulp (2^-21 absolute on `[0.5, 2]`), `sqrt` as `1 / inversesqrt` (2 ulp, then 2.5), a sum
//! at `2·γ(n)`. The weights are held to that bound alone: every one passes through `exp`, which
//! the elementwise families showed moves a conforming driver's RMS past the floor's multiple.
//!
//! **Top-k is discrete, so it is held to the reference's selection, except across a near-tie.**
//! Each score is an interval, its value plus or minus its bound. In each slot the GPU's pick must
//! be one the reference could have made: no expert still unpicked may have a score whose interval
//! lies wholly above the pick's ([`check_selection`]). Where two intervals overlap the reference
//! cannot tell which is larger, so either order passes, and the case counts how often the GPU
//! took the other one. Where both scores are exact (softmax ranking raw logits, with no bias and
//! no groups) the intervals are points, and an equal pair must go to the lower id, as the shader's
//! arg-max resolves it. The weights are then taken over the GPU's own selection, since a near-tie
//! decided the other way legitimately changes the renormalising sum. Cases plant both: an exact
//! tie on the raw-logit path (the lower id must win) and two logits one ulp apart on the
//! probability paths (either may). Group-limited routing chooses groups by their top-two sums,
//! also discrete; its inputs are redrawn until no kept group's interval overlaps a dropped one's
//! and no group's second and third scores overlap, so group near-ties are not exercised
//! (docs/backlog/per-kernel-moe-recurrent-cases.md).
//!
//! **The accumulate** kernels add `n_used` products in slot order and, with `-DUSE_RES`, the
//! residual; the non-residual builds overwrite `dst` with the sum. The bound
//! is the same per-step evaluation; the floor is a host f32 evaluation in that order with each
//! `acc += w · d` fused (`ACC_FLOOR`), and the RMS is judged, since nothing transcendental is
//! involved. Fusing is RADV's choice, not the spec's, so each case also checks that the written
//! order keeps its RMS within `RMS_MULTIPLE` times the floor's ([`conforming_floors`]).
//! `moe_weight_scale` is one multiply per output, held by the bound alone.
//!
//! **The quantizers** are spec-exact: the scale and reciprocal are `exact_div`, the codes
//! `roundEven` of a correctly rounded product, the outlier's remainder a `precise` product and
//! difference, and the maxima exact. So their codes, scales (with the outlier build's split
//! mark) and remainders are held to [`emulate::quantize`] bit for bit; that is not a model of an
//! order but the spec's correctly rounded operations. The stored block sum `sact` is a subgroup
//! sum of 32 products rounded to f16, held to its bound plus one f16 ulp. The inputs carry blocks
//! shaped like a first token's ([`outlier_rows`]): one activation of [`OUTLIER`] among values under
//! [`ORDINARY_MAX`] (a split), one ten times the rest (no split), an outlier alone in an otherwise
//! zero block (a zero scale and a negative-zero mark), two equal maxima and an all-zero block.
//!
//! **The batched arm's expert GEMMs** and the measurements of the routed-expert int8
//! workarounds are [`super::moe_mmq`]'s, which reads the quantizers' outputs these cases check.
//!
//! **Planted faults**: the router's renormalisation dropped, and selection by the biased logit
//! (the bug `moe_groups_bias_parity` was written for); an expert slot dropped from the
//! accumulate; the plain quantizer's emulation against the outlier build; and the precision-class
//! plant, `moe_scatter_reduce` accumulating in f16 (an edited copy,
//! [`a_planted_f16_expert_accumulate_exceeds_the_bound`]).

use super::direct::{
    DirectCase, Judged, down, down_f32, down_u32, measure_direct_orders, record, run_direct_family,
    up_f32, up_u32, zeros,
};
use super::elementwise::{Bounded, ulp32, uniform};
use super::{Lcg, store_ulp};
use crate::VulkanBackend;
use crate::precision::{Q8_OUTLIER, Q8_PLAIN};
use crate::precision_table::Store;
use half::f16;
use infr_core::backend::{Buffer, BufferUsage};
use infr_core::emulate::{self, BLOCK, Quantized};
use infr_testkit::bound::{self, Score};

/// The case ids of these families, as the table's rows name them.
pub(super) const CASE_IDS: [&str; 4] = [
    "moe_router",
    "moe_accumulate",
    "moe_quant",
    "moe_swiglu_oai",
];

mod accumulate;
mod bounded;
mod quantizers;
mod router;
mod swiglu;

use accumulate::{ACC_NE, ACC_ROWS, ACC_USED, ACCS, Acc, acc_case, acc_run};
pub(super) use bounded::{
    FUSED, Floors, WRITTEN, bounded_score, conforming_floors, differ, forms_note, ln,
    order_figures, sigmoid, sqrt,
};
pub(super) use quantizers::{
    ORDINARY_MAX, OUTLIER, OUTLIER_SWEEP, Stored, block_scale, outlier_rows, quant_bufs, stored,
};
use quantizers::{QUANT_K, QUANT_TOKENS, TIED_MAX, judge_quant, quant_case};
use router::{
    ROUTERS, Router, SIGMOID, boundary_ties, check_selection, judge_router, router_b_case,
    router_case, router_inputs, run_topk, selection, weights,
};
use swiglu::swiglu_cases;

// ─── the families ─────────────────────────────────────────────────────────────────────────────

fn cases() -> Vec<DirectCase> {
    let mut out: Vec<DirectCase> = ROUTERS.into_iter().map(router_case).collect();
    out.push(router_b_case(ROUTERS[0]));
    out.push(router_b_case(ROUTERS[2]));
    out.extend(ACCS.into_iter().map(acc_case));
    out.extend(swiglu_cases());
    for gather in [false, true] {
        for hi in [false, true] {
            out.push(quant_case(gather, hi));
        }
    }
    out
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_router_matches_its_emulation() {
    run_direct_family("moe_router", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_accumulate_matches_its_emulation() {
    run_direct_family("moe_accumulate", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_quant_matches_its_emulation() {
    run_direct_family("moe_quant", cases());
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_swiglu_oai_matches_its_emulation() {
    run_direct_family("moe_swiglu_oai", cases());
}

/// MEASUREMENT: the accumulate kernels against their floors' order models, bit for bit
/// ([`measure_direct_orders`]). Called by `measure_reduction_orders`.
pub(super) fn measure_moe_orders() {
    let picked: Vec<DirectCase> = cases()
        .into_iter()
        .filter(|c| c.family == "moe_accumulate")
        .collect();
    measure_direct_orders("moe", picked);
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The router's renormalisation dropped: the GPU runs DeepSeek V3's router with `norm_w` off,
/// and its weights are scored against the renormalised reference. A wrong selection rule:
/// ERNIE's ids are held to a reference that ranks the biased logit, not the biased probability
/// (the bug `moe_groups_bias_parity` was written against).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_router_fault_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted router faults: no Vulkan device");
        return;
    };
    let c = ROUTERS[3];
    let (logits, bias) = router_inputs(&c, 0xfa17);
    let plain = Router { norm_w: false, ..c };
    let (ids, wts) = run_topk(&be, &c, &plain, &logits, &bias).unwrap();
    let j = judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias));
    let err = j
        .verdict()
        .expect_err("unrenormalised weights must exceed the bound");
    say!("planted dropped renormalisation, caught by the bound: {err}");

    // ERNIE's router with a bias large enough to reorder the probabilities, not the logits.
    let c = Router {
        bias_range: (0.0, 0.3),
        tie: false,
        ..ROUTERS[2]
    };
    let (logits, bias) = router_inputs(&c, 0xfa18);
    let (ids, wts) = run_topk(&be, &c, &c, &logits, &bias).unwrap();
    let by_logit = |l: &[f32]| -> Vec<Bounded> {
        l.iter()
            .zip(&bias)
            .map(|(&x, &b)| Bounded::exact(x + b))
            .collect()
    };
    let j = judge_router(&c, &logits, &bias, &ids, &wts, &by_logit);
    let err = j
        .fail
        .expect("selection by the biased logit must disagree with the GPU");
    say!("planted selection by the biased logit, caught by the selection check: {err}");
    judge_router(&c, &logits, &bias, &ids, &wts, &|l| selection(&c, l, &bias))
        .verdict()
        .expect("the same run passes against its own rule");
}

/// An expert slot dropped from the accumulate (its weight read as zero), scored against the
/// reference with the slot in.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_expert_slot_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted dropped slot: no Vulkan device");
        return;
    };
    let r = acc_run(&be, Acc::Accumulate { prescaled: false }, true).unwrap();
    let s = bounded_score(&r.got, &r.want, &r.mag, &|_| 0.0, Some(&r.floors[0].1));
    let err = s
        .verdict()
        .expect_err("a dropped slot must exceed the bound");
    say!(
        "planted dropped expert slot, caught by {}: {err}",
        super::elementwise::caught_by(&s)
    );
}

/// The plain quantizer's emulation against the outlier build's output: the split blocks' codes,
/// scales and remainders disagree.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_plain_quantizer_disagrees_with_the_outlier_build() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted quantizer: no Vulkan device");
        return;
    };
    let k = QUANT_K;
    let x = outlier_rows(QUANT_TOKENS, k, 0x9a17, OUTLIER);
    let bx = up_f32(&be, &x, BufferUsage::Activations);
    let bufs = quant_bufs(&be, QUANT_TOKENS, k);
    record(&be, |rec| {
        rec.quant_q8_with(
            bx.as_ref(),
            bufs[0].as_ref(),
            bufs[1].as_ref(),
            bufs[2].as_ref(),
            Some(bufs[3].as_ref()),
            QUANT_TOKENS,
            k,
        );
        Ok(())
    })
    .unwrap();
    let got = stored(&be, &bufs, QUANT_TOKENS, k, true);
    let rows: Vec<&[f32]> = x.chunks(k).collect();
    judge_quant(&rows, &got, k, true)
        .verdict()
        .expect("the outlier build matches its own emulation");
    let err = judge_quant(&rows, &got, k, false)
        .verdict()
        .expect_err("the plain emulation must disagree on the split blocks");
    say!("planted plain quantizer, caught by the exact check: {err}");
}

/// `moe_scatter_reduce.comp`'s accumulate, and the planted copy's, whose sum clears its low 13
/// mantissa bits (keeping f16's ten) after every add. Integer bitmask truncation keeps the copy
/// free of the f16 extensions, prevents drivers from eliding an `unpackHalf2x16(packHalf2x16(…))`
/// round-trip back to f32, and avoids driver-dependent `packHalf2x16` rounding modes.
const SCATTER_ACC_LINE: &str = "acc += w * y_all[p * pc.ne + c];";
const F16_SCATTER_ACC_LINE: &str =
    "acc = uintBitsToFloat(floatBitsToUint(acc + w * y_all[p * pc.ne + c]) & 0xFFFFE000u);";

/// The precision-class plant: a copy of `moe_scatter_reduce` that accumulates in f16, compiled by
/// `glslc` from the build's own arguments and run beside the built kernel on the same operands.
/// The built kernel passes; the copy fails the bound. The operands are scaled so the f16 sums stay
/// finite: an overflow to infinity would fail any check and say nothing of the rounding.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_expert_accumulate_exceeds_the_bound() {
    let Some(be) = super::elementwise::backend(&[]) else {
        say!("SKIPPED the planted f16 accumulate: no Vulkan device");
        return;
    };
    let (rows, k, ne) = (ACC_ROWS, ACC_USED, ACC_NE);
    let mut rng = Lcg::new(0xf16);
    let y: Vec<f32> = (0..rows * k * ne).map(|_| rng.value(false, 2.0)).collect();
    let w: Vec<f32> = (0..rows * k)
        .map(|_| uniform(&mut rng, 0.01, 0.5))
        .collect();
    let perm: Vec<u32> = (0..(rows * k) as u32).rev().collect();
    let (mut want, mut mag) = (Vec::new(), Vec::new());
    for r in 0..rows {
        for i in 0..ne {
            let terms: Vec<Bounded> = (0..k)
                .map(|s| {
                    let p = perm[r * k + s] as usize;
                    Bounded::exact(w[p]).mul(Bounded::exact(y[p * ne + i]))
                })
                .collect();
            want.push(Bounded::sum(terms.iter().copied()));
            mag.push(terms.iter().map(|t| t.v.abs()).sum());
        }
    }
    let mut push = [0u8; 16];
    for (i, v) in [rows, ne, k, 0].into_iter().enumerate() {
        push[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_ne_bytes());
    }
    let ids: &[f32] = bytemuck::cast_slice(&perm);
    let groups = (rows * ne).div_ceil(64) as u32;
    let run = |name: &'static str, spv: &[u32]| {
        let kern = be.kernel(name, spv, 4, 16);
        be.run_kernel(kern, &[&y, &w, ids], rows * ne, &push, groups)
            .expect("run the scatter reduce")
    };
    let built = run(
        "moe_scatter_reduce",
        crate::kernels::moe_scatter_reduce_spv(),
    );
    let s = bounded_score(&built, &want, &mag, &|_| 0.0, None);
    super::elementwise::verdict(&s, false).expect("the built kernel passes");
    let planted = super::elementwise::edited(
        "moe_scatter_reduce",
        &[(SCATTER_ACC_LINE, F16_SCATTER_ACC_LINE)],
    );
    let got = run("moe_scatter_reduce_f16_acc_planted", &planted);
    assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
    let s = bounded_score(&got, &want, &mag, &|_| 0.0, None);
    let err = super::elementwise::verdict(&s, false)
        .expect_err("an f16 accumulator must exceed the bound");
    say!("planted f16 expert accumulate, caught by the bound: {err}");
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The selection check on hand-made scores: an exact tie must go to the lower id; overlapping
/// intervals pass in either order and count as decided the other way; a score wholly above the
/// pick fails.
#[test]
fn the_selection_check_takes_either_side_of_a_near_tie_only() {
    let p = |v: f64, e: f64| Bounded { v, e };
    let all = [true; 3];
    let exact = [p(1.0, 0.0), p(1.0, 0.0), p(0.5, 0.0)];
    assert_eq!(check_selection(&exact, &all, &[0, 1]), Ok(0));
    assert!(
        check_selection(&exact, &all, &[1, 0]).is_err(),
        "an exact tie goes to the lower id"
    );
    let near = [p(1.0, 1e-6), p(1.0 + 1e-7, 1e-6), p(0.5, 1e-6)];
    assert_eq!(check_selection(&near, &all, &[1]), Ok(0));
    assert_eq!(
        check_selection(&near, &all, &[0]),
        Ok(1),
        "inside the near-tie"
    );
    assert!(
        check_selection(&near, &all, &[2]).is_err(),
        "0.5 lies wholly below 1.0"
    );
    assert!(
        check_selection(&near, &[true, true, false], &[2]).is_err(),
        "a masked expert"
    );
    assert!(
        check_selection(&near, &all, &[1, 1]).is_err(),
        "an expert taken twice"
    );
    assert_eq!(boundary_ties(&near, &all, 1), 1);
    assert_eq!(
        boundary_ties(&exact, &all, 1),
        0,
        "exact scores have no near-tie"
    );
}

/// The router's weights on a hand-worked row: softmax over the selected logits 0 and ln 3 gives
/// 1/4 and 3/4, and the bound is a few ulp of each, not wide enough to admit a wrong gating.
#[test]
fn the_router_weights_match_a_hand_worked_row() {
    let c = Router {
        n_expert: 3,
        n_used: 2,
        tokens: 1,
        ..ROUTERS[0]
    };
    let l = [0.0f32, 3f32.ln(), -5.0];
    let w = weights(&c, &l, &[1, 0]);
    for (b, want) in w.iter().zip([0.75, 0.25]) {
        assert!((b.v - want).abs() < 1e-7, "{b:?}");
        assert!(b.e < 64.0 * ulp32(want) && b.e > ulp32(want), "{b:?}");
    }
    let sig = weights(
        &Router {
            gating: SIGMOID,
            ..c
        },
        &l,
        &[1, 0],
    );
    assert!(
        (sig[0].v - w[0].v).abs() > 100.0 * w[0].e,
        "sigmoid is not softmax"
    );
}

/// The planted quantizer blocks do what the module doc says, on the host emulation: blocks 0 to
/// 3 and 5 split, 4, 6 and 7 do not, and the zero block's scale is zero.
#[test]
fn the_outlier_rows_split_where_planted() {
    let x = outlier_rows(2, QUANT_K, 1, OUTLIER);
    for row in x.chunks(QUANT_K) {
        let q: Quantized = emulate::quantize(Q8_OUTLIER, row).unwrap();
        let split: Vec<bool> = (0..8).map(|b| q.hres[b].is_some()).collect();
        assert_eq!(split, [true, true, true, true, false, true, false, false]);
        assert_eq!(q.dact[7], 0.0);
        let b6 = &row[6 * BLOCK..7 * BLOCK];
        let at_max = b6.iter().filter(|v| v.abs() == TIED_MAX).count();
        assert_eq!(
            at_max, 2,
            "block 6 holds two equal maxima and nothing larger"
        );
        assert!(b6.iter().all(|v| v.abs() <= TIED_MAX));
        assert_eq!(block_scale(&row[..BLOCK], true), q.dact[0].abs());
    }
}

/// `conforming_floors` refuses a candidate whose RMS passes `RMS_MULTIPLE` times the adopted
/// floor's, and passes one inside it: the check can fail.
#[test]
fn a_conforming_order_past_the_multiple_is_refused() {
    let floors: Floors = vec![
        ("adopted", vec![1.0]),
        ("near", vec![1.5]),
        ("far", vec![3.0]),
    ];
    let rms = |h: &[f32]| f64::from(h[0]);
    let (_, fail) = conforming_floors(&floors[..2].to_vec(), "adopted", &rms);
    assert_eq!(fail, None);
    let (note, fail) = conforming_floors(&floors, "adopted", &rms);
    let fail = fail.expect("a candidate at 3x must be refused");
    assert!(fail.contains("far") && !fail.contains("near"), "{fail}");
    assert!(note.contains("near 1.500x"), "{note}");
}
