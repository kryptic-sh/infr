//! The per-kernel GPU precision harness, for the float GEMV and GEMM families:
//! each case runs a kernel on inputs of its own through the backend, reads back the dispatch tags
//! the run recorded, and holds the output to an f64 reference over the operands rounded as the
//! tag's descriptor says.
//!
//! **Why it lives in the crate and not in `tests/`.** [`check_tag`] is test-only
//! (`#[cfg(test)]`), so an integration test cannot call it, and exposing the table through a
//! feature would make it public API only for this. The GPU cases are `#[ignore]`d like
//! every GPU test: `INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --lib --run-ignored all -E
//! 'test(kernel_precision)' --test-threads 1 --no-capture`.
//!
//! **A case** is one `Op::Linear` of `m` rows over an `n × k` weight of one dtype. Which kernel it
//! runs depends on the device, so [`expected_stem`] names it for the float cases (and
//! [`KqFmaCase::stem`] for the fp32 K-quant prefill GEMM cases); the case fails if the run
//! dispatched another kernel, if any tag the run recorded fails [`check_tag`], or if the run left
//! an op untagged or inconsistent. The expected stem's row names the case id (`float_gemv`,
//! `float_gemm_fma`, `float_gemm_coopmat`, `kq_fma_gemm`, `q2_gemm_coopmat`) that holds it, and
//! [`the_table_and_the_harness_name_the_same_cases`] keeps the two lists equal.
//!
//! **The bound** is [`infr_testkit::bound`]: `2·γ(k)·Σ|t_i|` per output, plus one ulp of the
//! stored type where the row says the kernel stores narrow, and the RMS of `err / (u·Σ|t_i|)` at
//! or under [`bound::RMS_MULTIPLE`] times the case's noise floor. The reference is the exact sum
//! of the products of the operands the descriptor rounds (an f16 activation and weight for the
//! coopmat tile), so what is left is the f32 accumulation in the kernel's own order.
//!
//! **The floor** is the RMS of a host f32 sum over the same operands, taken in the reduction
//! order of the kernel's [`Order`] class (read from its shader: [`order_of`]), because the floor
//! depends on the order: a sequential sum of these inputs sits several times above a lane-parallel
//! tree. A coopmat tile's floor is its matrix unit's accumulate where the harness models that
//! unit: RDNA3's WMMA ([`Order::CoopmatRdna3`], [`coopmat_rdna3_dot`]), fitted bit for bit on the
//! RX 7900 XTX, and RDNA4's ([`Order::CoopmatRdna4`], [`coopmat_rdna4_dot`]), fitted bit for bit
//! on the RX 9060 XT, each of which rounds coarser than an f32 add. On any other coopmat device the
//! floor is the sequential placeholder and each case's line says the unit is unmodelled there
//! ([`CoopmatUnit`]); the same [`bound::RMS_MULTIPLE`] applies either way. Xe1's
//! accumulate is known on the 8x8x16 tile only ([`Order::CoopmatXe1`], held to the Arc A750 by
//! [`xe1_order`] and [`float_cm8`]), so it is the floor of the 8x8x16 float GEMMs and of nothing
//! else.
//!
//! **When a floor looks off** (a case's RMS far from its floor), run `measure_reduction_orders` on
//! that device under `INFR_MEASURE=1`: it prints, per reduction order class, whether the GPU adds
//! in the order the floor models, bit for bit. It is a measurement and gates nothing (some orders
//! are a compiler's choice, and a correct driver may differ); a class that differs says which
//! `Order` to add or fix.
//!
//! **Planted faults** keep the checker honest ([`a_planted_f16_store_exceeds_the_bound`],
//! [`a_planted_dropped_k_slice_exceeds_the_bound`],
//! [`a_planted_dropped_kq_fma_k_slice_exceeds_the_bound`]); none edits a shader.
//!
//! **The Q2_0 and PQ2_0 coopmat GEMMs** (the 64x64 tile and `gemm.q2_warp`'s warp tiles) are
//! [`q2_gemm`]'s, with the same bound and floor.
//! **The 8x8x16 float prefill GEMM** (`gemm.float_cm8`) is the family of [`float_cm8`], whose cases
//! add ragged widths and weight offsets.
//!
//! **The int8 kernels** (the dp4a GEMVs, the dense `mmq` GEMM, the dp4a K-quant GEMM and the
//! int8 cooperative-matrix GEMM) are the families of [`int8`], which share this module's runner,
//! dispatch check and lane trees and say how their bound and floor differ. [`int8_order`] holds the
//! int8 GEMVs and the plain quantizer's block sums to their orders bit for bit.
//!
//! **The attention kernels** (the decode split and its combine, the rows-batched split-K
//! `attn_partial_mrows` at 32 and 16 lanes, the flash kernels and their combine, `attn_nc_fa`,
//! MLA and `attn.comp`) are the families of [`attention`], whose bound is derived per kernel from
//! the softmax's steps rather than one dot product's `γ(k)`.
//!
//! **The norms, activations, rope, softcap, the row softmax, argmax and the plumbing ops**
//! are the families of [`elementwise`]. They declare no precision and file no dispatch tag, so a
//! case checks the kernels it dispatched from the recorded grids, and its bound comes from the
//! Vulkan spec's precision for each operation its shader writes.
//!
//! **The MoE router, the accumulate across experts and the int8 quantizers** are the
//! families of [`moe`], **the expert GEMMs** [`moe_mmq`]'s; **the EXL3 trellis dequant, its
//! decode GEMV and the Hadamard transforms**, with the measurement of its prefill GEMM's
//! workaround, are [`exl3`]'s; **the convolutions and the DeltaNet recurrence** are
//! [`recurrent`]'s; **the F16 builds of the BF16 GEMV**, which no model run selects yet,
//! [`f16_gemv`]'s; **the subgroup decode GEMV at every width** is [`sg_gemv`]'s; **the K-quant
//! GEMVs over Q4_K and Q6_K** are [`kq_gemv`]'s. They drive the recorder directly ([`direct`]), so
//! each stage is judged on the inputs it reads, and record precision tags under an open op, held
//! to the table.

/// Print a line of the harness's report. Only a `#[test]` reaches this module and no `tracing`
/// subscriber is installed under one, so a `tracing` line would never show; `cargo nextest ...
/// --no-capture` shows these. The one print site of the file, so the marker is stated once.
macro_rules! say {
    ($($arg:tt)*) => {
        // print-ok: test-harness diagnostics, reached only by `#[test]`s (HARNESS_FILES)
        println!($($arg)*)
    };
}

use crate::VulkanBackend;
use crate::precision_table::{Row, Store, TABLE, check_tag, row_of};
use half::{bf16, f16};
use infr_core::backend::Backend;
use infr_core::emulate;
use infr_core::emulate::order::{
    Order, SPLIT_K_TILE_BK, coopmat_fresh_acc_dot, coopmat_rdna3_dot, coopmat_rdna4_dot,
    coopmat_xe1_dot, dot_in_order, sum_in_order,
};
use infr_core::graph::{Graph, Op};
use infr_core::precision::{Act, DispatchTag, Phase, Precision, Round, Weight};
use infr_core::tensor::{DType, TensorDesc};
use infr_testkit::bound::{self, Score};
use std::sync::Arc;

pub mod attention;
mod direct;
mod elementwise;
mod exl3;
mod f16_gemv;
mod float_cm8;
mod float_linear;
mod floor;
mod int8;
mod int8_order;
mod kq_fma;
mod kq_gemv;
mod moe;
mod moe_mmq;
mod operands;
mod q2_gemm;
mod recurrent;
mod reference;
mod rounding;
mod runner;
mod sg_gemv;
mod xe1_order;

pub use elementwise::{DIV_ULPS, ROUNDED_ULPS, RSQRT_ULPS};
use float_linear::{
    Case, FRESH_ACC, FRESH_ACC_KEY, KQ_FMA, NO_FMA_WIDE, NO_KQ_FMA, cases, expected_stem,
    family_of, fresh_acc_twin, judge, run_family, score_run,
};
pub use floor::CoopmatUnit;
use floor::{FRESH_ACC_BK, FRESH_ACC_SUFFIX, host_floor, host_floor_n, order_of};
use kq_fma::{KqFmaCase, kq_fma_cases, kq_fma_inputs, score_kq_fma_run};
use operands::{Inputs, Lcg, W_DECADES, X_DECADES, add_outlier, inputs, pack_weight, zero_block};
pub use reference::store_ulp;
use reference::{reference, reference_n, round_operands, slack};
use rounding::{SAMPLED_ROWS, assert_most_round, exact_and_host, measured_stem, rounded_of};
use runner::{
    LinearRun, Run, assert_built_stems_are_cased, check_dispatch, linear_run_config, run,
    run_linear, run_linear_add, run_linear_with,
};

/// Output columns of every case: a multiple of 64 and 128, so the GEMM tiers take it.
const N: usize = 128;

/// The case ids the table's rows may name for the kernels this harness runs.
const CASE_IDS: [&str; 5] = [
    "float_gemv",
    "float_gemm_fma",
    "float_gemm_coopmat",
    "kq_fma_gemm",
    "q2_gemm_coopmat",
];

/// [`FRESH_ACC`] is [`NO_KQ_FMA`] and the two pins the fresh-accumulator cases add, so the
/// float-case pins cannot drift apart from it.
#[test]
fn the_fresh_accumulator_pins_extend_the_float_case_pins() {
    assert!(FRESH_ACC.starts_with(NO_KQ_FMA));
    assert_eq!(
        &FRESH_ACC[NO_KQ_FMA.len()..],
        [("gemm.float_coopmat", "true"), (FRESH_ACC_KEY, "true")]
    );
}

/// The long dot product of the set, beside `k = 512`. At 4096 `γ(k)` is still far under one f16
/// ulp, so the bound keeps its meaning.
const LONG_K: usize = 4096;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemv_matches_its_emulation() {
    run_family("float_gemv");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemm_fma_matches_its_emulation() {
    run_family("float_gemm_fma");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn float_gemm_coopmat_matches_its_emulation() {
    run_family("float_gemm_coopmat");
}

// ─── fp32 K-quant prefill GEMM (`native_gemm_kq_fma` + `splitk_reduce`) ───────────────────────

/// Per-kernel precision check for `native_gemm_kq_fma` (and `splitk_reduce` on the
/// split-K cases): every format it has a build for, held to its exact f64 reference and its
/// [`Order::BlockedFma`] host floor on every GPU.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kq_fma_gemm_matches_its_emulation() {
    const ID: &str = "kq_fma_gemm";
    let Some(probe) = run(
        &Case::new(DType::F32, 1, 512),
        &infr_testkit::gen_f32(512, 1),
        &infr_testkit::f32_bytes(&infr_testkit::gen_f32(N * 512, 2)),
    ) else {
        infr_testkit::note_skip(&format_args!("{ID}: no Vulkan device"));
        return;
    };
    let mut ran = 0;
    let mut failures = Vec::new();
    let (mut worst, mut worst_rms) = (0.0f64, 0.0f64);
    for case in kq_fma_cases() {
        let need_shared = crate::kernels::native_gemm_kq_fma_shared_bytes(case.bn);
        if need_shared > probe.max_shared {
            infr_testkit::note_skip(&format_args!(
                "{ID} {}: needs {need_shared} B shared, device has {} B",
                case.label(),
                probe.max_shared
            ));
            continue;
        }
        let expect = case.stem();
        match family_of(expect) {
            Ok(f) if f == ID => {}
            Ok(other) => {
                failures.push(format!("{}: `{expect}` names `{other}`", case.label()));
                continue;
            }
            Err(why) => {
                failures.push(format!("{}: {why}", case.label()));
                continue;
            }
        }
        let inp = kq_fma_inputs(&case);
        let op = LinearRun {
            dtype: case.dtype,
            m: case.m,
            k: case.k,
            n: case.n,
            w_off: case.w_off,
            no_coopmat: true,
            tune: case.tune(),
        };
        let Some(r) = run_linear_with(&op, true, &inp.x, &inp.w_bytes) else {
            panic!(
                "{ID}: no device opened for `{}` after {ran} cases ran",
                case.label()
            );
        };
        ran += 1;
        match score_kq_fma_run(&case, &r, &inp) {
            Ok((score, order)) => {
                let verdict = score.verdict();
                say!(
                    "{ID} {:<36} {expect:<30} {} {score}; floor order {order:?}",
                    case.label(),
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                worst = worst.max(score.worst_ratio);
                worst_rms = worst_rms.max(score.rms_over_floor());
                if let Err(why) = verdict {
                    failures.push(format!("{}: {why}", case.label()));
                }
            }
            Err(why) => failures.push(format!("{}: {why}", case.label())),
        }
    }
    if ran == 0 {
        infr_testkit::note_skip(&format_args!(
            "{ID} on {}: device shared memory ({} B) cannot hold any tile",
            probe.device, probe.max_shared
        ));
        return;
    }
    say!(
        "RAN {ID} on {}: {ran} cases, worst ratio to the bound {worst:.4}, worst RMS over its floor {worst_rms:.3}",
        probe.device
    );
    assert!(failures.is_empty(), "{ID}:\n{}", failures.join("\n"));
}

/// The `Q2_0` / `PQ2_0` weights of [`kq_fma_cases`] hold every 2-bit code, so a case reads each
/// of the four values a code decodes to.
#[test]
fn the_ternary_kq_fma_cases_hit_every_code() {
    let cases: Vec<_> = kq_fma_cases()
        .into_iter()
        .filter(|c| matches!(c.dtype, DType::Q2_0 | DType::Pq2_0))
        .collect();
    assert!(!cases.is_empty());
    for case in cases {
        let (epb, bpb) = infr_gguf::block_layout(case.dtype);
        let inp = kq_fma_inputs(&case);
        let blocks = (case.w_off + case.n * case.k) / epb;
        let mut seen = [false; 4];
        for block in inp.w_bytes.chunks(bpb).take(blocks) {
            for byte in &block[2..] {
                (0..4).for_each(|j| seen[usize::from(byte >> (2 * j)) & 3] = true);
            }
        }
        assert_eq!(seen, [true; 4], "{}", case.label());
    }
}

/// `Linear+Add` on a `Q2_0` / `PQ2_0` weight: the tile has no residual build, so the pair runs
/// unfused, the tile then the add. Held to the Linear's f64 reference plus the residual, with the
/// add as one more term of the sum.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_ternary_kq_fma_linear_add_matches_its_reference() {
    const ID: &str = "the ternary kq_fma Linear+Add";
    let Some(probe) = run(
        &Case::new(DType::F32, 1, 512),
        &infr_testkit::gen_f32(512, 1),
        &infr_testkit::f32_bytes(&infr_testkit::gen_f32(N * 512, 2)),
    ) else {
        infr_testkit::note_skip(&format_args!("{ID}: no Vulkan device"));
        return;
    };
    let need_shared = crate::kernels::native_gemm_kq_fma_shared_bytes(64);
    if need_shared > probe.max_shared {
        infr_testkit::note_skip(&format_args!(
            "{ID}: needs {need_shared} B shared, device has {} B",
            probe.max_shared
        ));
        return;
    }
    let mut ran = 0;
    // Each format's depth for two k slices of its own blocks.
    for (dtype, k) in [(DType::Q2_0, 1152), (DType::Pq2_0, 1280)] {
        // A partial second row tile, direct and split.
        for splits in [1, 2] {
            let case = KqFmaCase {
                dtype,
                bn: 64,
                m: 130,
                k,
                n: N,
                w_off: 0,
                splits,
            };
            let inp = kq_fma_inputs(&case);
            let residual = infr_testkit::gen_f32(case.m * case.n, 7);
            let op = LinearRun {
                dtype,
                m: case.m,
                k: case.k,
                n: case.n,
                w_off: 0,
                no_coopmat: true,
                tune: case.tune(),
            };
            let Some(r) = run_linear_add(&op, &inp.x, &inp.w_bytes, &residual) else {
                panic!("{ID}: no device opened after {ran} cases ran");
            };
            let expect = case.stem();
            let tiles: Vec<_> = r.tags.iter().filter(|t| t.kernel == expect).collect();
            assert!(
                tiles.len() == 1 && r.tags.iter().any(|t| t.kernel == "add"),
                "{}: expected `{expect}` then `add`, got {:?}",
                case.label(),
                r.tags.iter().map(|t| t.kernel).collect::<Vec<_>>()
            );
            let reduced = r.tags.iter().any(|t| t.kernel == "splitk_reduce");
            assert_eq!(reduced, splits > 1, "{}: split-K", case.label());
            let tile = [*tiles[0]];
            let (prec, row) = check_dispatch(&tile, expect).unwrap();
            let (mut want, mut mag) =
                reference_n(&prec, &inp.x, &inp.w, (case.m, case.k, case.n)).unwrap();
            for ((w, m), &res) in want.iter_mut().zip(&mut mag).zip(&residual) {
                *w += f64::from(res);
                *m += f64::from(res.abs());
            }
            let score = bound::score(&r.got, &want, &mag, case.k + 1, &|v| slack(row, v));
            say!("kq_fma Linear+Add {}: {score}", case.label());
            assert!(
                score.worst_ratio <= 1.0,
                "{}: past its bound: {score}",
                case.label()
            );
            ran += 1;
        }
    }
    assert_eq!(ran, 4);
}

/// Planted fault for `kq_fma_gemm` + `splitk_reduce`: zeroing one K slice's activations models a
/// split-K reduce dropping a plane (or the GEMM dropping a K range) without editing a shader. The
/// unmodified split-K Q4_K kernel's output exceeds the bound against the original activations, and
/// passes against the activations it actually ran on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_kq_fma_k_slice_exceeds_the_bound() {
    let case = KqFmaCase {
        dtype: DType::Q4K,
        bn: 64,
        m: 64,
        k: 1024,
        n: N,
        w_off: 0,
        splits: 4,
    };
    let inp = kq_fma_inputs(&case);
    let mut dropped = inp.x.clone();
    for row in dropped.chunks_mut(case.k) {
        row[case.k / 4..case.k / 2].fill(0.0);
    }
    let op = LinearRun {
        dtype: case.dtype,
        m: case.m,
        k: case.k,
        n: case.n,
        w_off: case.w_off,
        no_coopmat: true,
        tune: case.tune(),
    };
    let Some(r) = run_linear_with(&op, true, &dropped, &inp.w_bytes) else {
        infr_testkit::note_skip(&"the planted dropped kq_fma K slice: no Vulkan device");
        return;
    };
    let (bad_score, _) = score_kq_fma_run(&case, &r, &inp)
        .expect("dispatch and grid checks succeed on the real split-K run");
    let err = bad_score
        .verdict()
        .expect_err("a dropped split-K slice must exceed the kq_fma_gemm bound");
    say!("planted dropped kq_fma K slice, caught: {err}");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    assert!(bad_score.worst_ratio > 1.0, "{bad_score}");
    let clean = Inputs {
        x: dropped,
        w: inp.w,
        w_bytes: inp.w_bytes,
    };
    let (ok_score, _) = score_kq_fma_run(&case, &r, &clean).unwrap();
    ok_score
        .verdict()
        .expect("the same output is right for the activations it ran on");
}

// ─── planted faults ───────────────────────────────────────────────────────────────────────────

/// The fma GEMM case the planted faults corrupt: f32 weights on a device with cooperative
/// matrices masked and `gemm.fma_wide_min_m` pinned above 64, so every device takes
/// `native_gemm_fma_f32`.
const PLANTED: Case = Case::new(DType::F32, 64, 512)
    .without_coopmat()
    .tuned(NO_FMA_WIDE);

/// The unperturbed run of [`PLANTED`] on positive operands, where an output is its own `Σ|t|`:
/// the run and its inputs, after checking the dispatch and that every output is inside its bound.
/// The RMS is not checked here: a sequential f32 sum of same-sign terms rounds at the size of the
/// running total, so its error in units of `u·Σ|t|` is several times that of mixed signs, and the
/// bound is what the fault is measured against.
fn planted_baseline() -> Option<(Run, Inputs)> {
    let inp = inputs(PLANTED.dtype, PLANTED.m, PLANTED.k, true);
    let r = run(&PLANTED, &inp.x, &inp.w_bytes)?;
    let (prec, row) = check_dispatch(&r.tags, "native_gemm_fma_f32")
        .unwrap_or_else(|why| panic!("the unperturbed {} run: {why}", PLANTED.label()));
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (PLANTED.m, PLANTED.k)).unwrap();
    let s = bound::score(&r.got, &want, &mag, PLANTED.k, &|v| slack(row, v));
    assert!(
        s.worst_ratio <= 1.0,
        "the unperturbed {} run is over its bound: {s}",
        PLANTED.label()
    );
    Some((r, inp))
}

/// A kernel that stores its f32 result through an f16 (a copy of `native_gemm_fma_f32` with a
/// `float16_t` store) writes each output rounded to f16, whatever it accumulated in: so the
/// planted fault is the real kernel's output rounded to f16. The row of an f32 kernel names no
/// narrow store, so the output is over its bound; the same output passes where the row says the
/// kernel stores f16, which shows the ulp term is the only thing that admits it.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_f16_store_exceeds_the_bound() {
    let Some((r, inp)) = planted_baseline() else {
        infr_testkit::note_skip(&"the planted f16 store: no Vulkan device");
        return;
    };
    let stored: Vec<f32> = r
        .got
        .iter()
        .map(|&v| emulate::round(Round::F16, v))
        .collect();
    let err = judge(&PLANTED, &r, &stored, &inp, "native_gemm_fma_f32")
        .expect_err("an f16 store must exceed the bound of an f32 kernel");
    say!("planted f16 store, caught: {err}");
    assert!(
        err.contains("its bound"),
        "caught by the bound itself: {err}"
    );
    // The checker's own measurement of the fault, for the report.
    let (prec, row) = check_dispatch(&r.tags, "native_gemm_fma_f32").unwrap();
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (PLANTED.m, PLANTED.k)).unwrap();
    let s = bound::score(&stored, &want, &mag, PLANTED.k, &|v| slack(row, v));
    assert!(s.worst_ratio > 1.0, "{s}");
    let f16_row = Row {
        narrow: &[Store::F16],
        ..*row
    };
    let admitted = bound::score(&stored, &want, &mag, PLANTED.k, &|v| slack(&f16_row, v));
    say!("planted f16 store: {s}; with the f16 store declared: {admitted}");
    assert!(
        admitted.worst_ratio <= 1.0,
        "one f16 ulp must admit an f16 store: {admitted}"
    );
}

/// A kernel that drops a K slice (a split-K partial never added, a loop one tile short) returns
/// the output without that slice's partial sum, which is exactly what the unmodified kernel
/// returns on activations whose columns of the slice are zero. So the fault is that run, scored
/// against the reference of the activations as they were.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_dropped_k_slice_exceeds_the_bound() {
    let (m, k) = (PLANTED.m, PLANTED.k);
    let inp = inputs(PLANTED.dtype, m, k, false);
    let mut dropped = inp.x.clone();
    for row in dropped.chunks_mut(k) {
        row[k / 4..k / 2].fill(0.0);
    }
    let Some(r) = run(&PLANTED, &dropped, &inp.w_bytes) else {
        infr_testkit::note_skip(&"the planted dropped K slice: no Vulkan device");
        return;
    };
    let err = judge(&PLANTED, &r, &r.got, &inp, "native_gemm_fma_f32")
        .expect_err("a dropped K slice must exceed the bound");
    say!("planted dropped K slice, caught: {err}");
    let clean = Inputs {
        x: dropped,
        w: inp.w.clone(),
        w_bytes: inp.w_bytes.clone(),
    };
    judge(&PLANTED, &r, &r.got, &clean, "native_gemm_fma_f32")
        .expect("the same output is right for the activations it ran on");
}

// ─── the order model against the GPU ──────────────────────────────────────────────────────────

/// Operands whose products are exact in f32 (small integers, and two terms of plus and minus 2^24
/// in the first chunk and the 37th element) and whose sums round, so a fused multiply-add cannot
/// change a result and a kernel's output is determined by the order it adds in alone.
fn exact_inputs(dtype: DType, m: usize, k: usize) -> Inputs {
    let mut rng = Lcg::new(0x0dd ^ (m * 131 + k) as u64 ^ dtype as u64);
    let mut small = || (rng.bits() % 7) as f32 - 3.0;
    let mut x: Vec<f32> = (0..m * k).map(|_| small()).collect();
    let mut w: Vec<f32> = (0..N * k).map(|_| small()).collect();
    for r in 0..m {
        x[r * k] = 4096.0;
        x[r * k + 37] = 4096.0;
    }
    for o in 0..N {
        w[o * k] = 4096.0;
        w[o * k + 37] = -4096.0;
    }
    let (w, w_bytes) = pack_weight(dtype, &w);
    Inputs { x, w, w_bytes }
}

/// How a host order model compares with one GPU run, bit for bit.
struct Disagreement {
    /// Outputs where the model and the GPU differ.
    differ: usize,
    /// Outputs where the model's sum is not the exact one, so the inputs made the order matter.
    rounded: usize,
    /// Outputs compared.
    n: usize,
    /// The device's name, architecture bucket and driver, as [`Run::device`] has them.
    device: String,
    /// The device's coopmat unit, as [`Run::unit`] has it.
    unit: CoopmatUnit,
}

/// Run `case` on [`exact_inputs`], check it dispatched `expect`, and compare its outputs with the
/// host sum in the order `model` gives for the run. `None` where no device opens;
/// `Some(Err(why))` where the case did not dispatch `expect` there.
fn order_disagreements(
    case: Case,
    expect: &str,
    model: &dyn Fn(&Run) -> Order,
) -> Option<Result<Disagreement, String>> {
    let inp = exact_inputs(case.dtype, case.m, case.k);
    let r = run(&case, &inp.x, &inp.w_bytes)?;
    if let Err(why) = check_dispatch(&r.tags, expect) {
        return Some(Err(why));
    }
    let sums: Vec<(f64, f32)> = exact_and_host(&inp, case.m, case.k, model(&r)).collect();
    assert_eq!(r.got.len(), sums.len());
    let differ = sums
        .iter()
        .zip(&r.got)
        .filter(|((_, host), got)| host.to_bits() != got.to_bits())
        .count();
    Some(Ok(Disagreement {
        differ,
        rounded: rounded_of(sums),
        n: case.m * N,
        device: r.device,
        unit: r.unit,
    }))
}

/// The K lengths an order class is measured at, where its kernel takes both.
const ORDER_KS: &[usize] = &[512, LONG_K];

/// One kernel per reduction order class, with the case that dispatches it on any device that has
/// it and the K lengths it is measured at (a coopmat stem's own: another K routes to another
/// tile): `(class, stem, case, ks)`.
fn order_classes() -> [(&'static str, &'static str, Case, &'static [usize]); 11] {
    [
        (
            "sequential",
            "native_gemm_fma_f32",
            Case::new(DType::F32, 64, 512)
                .without_coopmat()
                .tuned(NO_FMA_WIDE),
            ORDER_KS,
        ),
        (
            "lane tree 64x1",
            "native_gemv_f16_anyk",
            Case::new(DType::F16, 1, 500),
            &[500],
        ),
        (
            "lane tree 64x4",
            "native_gemv_f32_v4",
            Case::new(DType::F32, 1, 512),
            ORDER_KS,
        ),
        (
            "lane tree 64x4, split",
            "native_gemv_f32_mo",
            Case::new(DType::F32, 1, 512).tuned(KQ_FMA),
            ORDER_KS,
        ),
        (
            "dot8",
            "native_bf16",
            Case::new(DType::Bf16, 1, 512),
            ORDER_KS,
        ),
        (
            "coopmat",
            "native_gemm_f16",
            Case::new(DType::F16, 64, 512),
            &[512],
        ),
        (
            "coopmat",
            "native_gemm_warp_bf16_n128",
            Case::new(DType::Bf16, 64, 512),
            ORDER_KS,
        ),
        (
            "coopmat, split-K",
            "native_gemm_warp_f16_sk",
            Case::new(DType::F16, 64, LONG_K),
            &[LONG_K],
        ),
        (
            "coopmat, fresh accumulators",
            "native_gemm_f16",
            Case::new(DType::F16, 64, 512).tuned(FRESH_ACC),
            &[512],
        ),
        (
            "coopmat, fresh accumulators",
            "native_gemm_warp_bf16_n128",
            Case::new(DType::Bf16, 64, 512).tuned(FRESH_ACC),
            ORDER_KS,
        ),
        (
            "coopmat, split-K, fresh accumulators",
            "native_gemm_warp_f16_sk",
            Case::new(DType::F16, 64, LONG_K).tuned(FRESH_ACC),
            &[LONG_K],
        ),
    ]
}

/// MEASUREMENT, not a gate, run only under `INFR_MEASURE=1`: for each reduction order class,
/// whether the GPU's output equals the host sum in the class's modelled order bit for bit, on
/// this device, at k = 512 and `LONG_K`. It is a measurement because some of these orders are a
/// compiler's choice (the `Dot8` chunk and lane orders are RADV's, see
/// `infr_core::emulate::order::DOT8_CHUNK_ORDER`); a correct driver may add in another order,
/// and a test that failed there would be failing hardware that is right. The
/// floors only need the order's class right statistically (`RMS_MULTIPLE` absorbs the rest).
///
/// When a case's RMS looks off against its floor, run this on that device
/// (`INFR_MEASURE=1 INFR_DEV=<dev> cargo nextest run -p infr-vulkan --lib --run-ignored all -E
/// 'test(measure_reduction_orders)' --no-capture`): a class printed as differing says that
/// device's kernel adds in another order than the floor models, and the floor of that class is
/// the thing to fix (a new `Order`), not the bound.
///
/// The coopmat classes run the device's own unit model where there is one ([`Order::CoopmatRdna3`],
/// [`Order::CoopmatRdna4`]) and RDNA3's on any unmodelled unit, so there they say whether that
/// model carries over; a device without cooperative matrices dispatches another kernel and prints
/// them as skipped.
///
/// It then measures the int8 kernels' classes ([`int8::measure_int8_orders`]: the GEMV's 16- and
/// 64-lane trees, the sequential `mmq` term, and the fma terms of the dp4a and int8 coopmat GEMMs)
/// the same way, on inputs whose every per-block term is exact in f32, so only how the kernel
/// accumulates the blocks can round. Last come the norms' and the softmax's row sums
/// ([`elementwise::measure_elementwise_orders`]), through copies that write each row's sum out,
/// then the direct cases' host floors bit for bit, in each candidate model of their order (the
/// MoE accumulates, [`moe::measure_moe_orders`]; the expert GEMMs,
/// [`moe_mmq::measure_mmq_orders`]; the EXL3 trellis GEMV and the Hadamard kernels,
/// [`exl3::measure_exl3_orders`]; the F16 builds of the BF16 GEMV,
/// [`f16_gemv::measure_f16_orders`]; the convolutions and DeltaNet,
/// [`recurrent::measure_recurrent_orders`]).
///
/// What it asserts: the inputs made most sums round (so a match says something), and every class
/// either ran or was printed as skipped with why. Host tests hold the same of the inputs in every
/// run, on a few rows of each case.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn measure_reduction_orders() {
    if infr_testkit::measurement_only() {
        return;
    }
    let classes = order_classes();
    let (mut ran, mut skipped) = (0, 0);
    for (class, plain, case, ks) in classes {
        let expect = measured_stem(&case, plain);
        for &k in ks {
            let case = Case { k, ..case };
            // The unit only steers the coopmat stems; one without a model of these tiles is
            // measured as RDNA3's.
            let model = |r: &Run| {
                let unit = match r.unit {
                    CoopmatUnit::Xe1 | CoopmatUnit::Unmodelled => CoopmatUnit::Rdna3,
                    modelled => modelled,
                };
                order_of(expect, unit, r.splits)
            };
            match order_disagreements(case, expect, &model) {
                None => {
                    skipped += 1;
                    infr_testkit::note_skip(&format_args!(
                        "order {class} (`{expect}` k={k}): no Vulkan device"
                    ));
                }
                Some(Err(why)) => {
                    skipped += 1;
                    infr_testkit::note_skip(&format_args!(
                        "order {class} (`{expect}` k={k}): {why}"
                    ));
                }
                Some(Ok(Disagreement {
                    differ,
                    rounded,
                    n,
                    device,
                    ..
                })) => {
                    ran += 1;
                    let verdict = if differ == 0 {
                        "matches bit for bit".to_string()
                    } else {
                        format!("{differ} of {n} outputs differ")
                    };
                    say!(
                        "order {class} (`{expect}` k={k}) on {device}: {verdict}; {rounded} of {n} sums round"
                    );
                    assert_most_round(rounded, n, &format!("`{expect}` k={k}"));
                }
            }
        }
    }
    let measured: usize = classes.iter().map(|c| c.3.len()).sum();
    assert_eq!(
        ran + skipped,
        measured,
        "every class ran or was listed as skipped"
    );
    int8::measure_int8_orders();
    attention::measure_attention_orders();
    elementwise::measure_elementwise_orders();
    moe::measure_moe_orders();
    moe_mmq::measure_mmq_orders();
    exl3::measure_exl3_orders();
    f16_gemv::measure_f16_orders();
    recurrent::measure_recurrent_orders();
    sg_gemv::measure_sg_gemv_orders();
    kq_gemv::measure_kq_gemv_orders();
}

/// The share of outputs, in percent, on which modelling `native_gemv_f16_anyk` as sequential must
/// disagree with the GPU: the host-side share of the same inputs is
/// `the_sequential_and_lane_tree_sums_of_the_exact_inputs_disagree_on_most_outputs`.
const MIN_ORDER_DISAGREEMENT_PERCENT: usize = 80;

/// The one order check that is a gate: `native_gemv_f16_anyk` is 64 lanes each adding every 64th
/// element, then a tree over the lanes, with a barrier between the two. No compiler can turn that
/// into an element-order sum, so modelling it as `Sequential` must disagree with the GPU on most
/// outputs of [`exact_inputs`], whatever the driver. It shows [`measure_reduction_orders`] can tell
/// an order from another.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_wrongly_modelled_order_disagrees_with_the_gpu() {
    let Some(measured) = order_disagreements(
        Case::new(DType::F16, 1, 500),
        "native_gemv_f16_anyk",
        &|_| Order::Sequential,
    ) else {
        infr_testkit::note_skip(&"the wrong order model: no Vulkan device");
        return;
    };
    let Disagreement {
        differ, n, device, ..
    } = match measured {
        Ok(m) => m,
        Err(why) => {
            infr_testkit::note_skip(&format_args!(
                "the wrong order model: this device does not run `native_gemv_f16_anyk` \
                ({why})"
            ));
            return;
        }
    };
    say!("native_gemv_f16_anyk modelled as Sequential on {device}: {differ} of {n} outputs differ");
    assert!(
        differ * 100 >= n * MIN_ORDER_DISAGREEMENT_PERCENT,
        "{differ} of {n}"
    );
}

/// The share of outputs, in percent, on which modelling `native_gemm_f16` as a plain f32 sum must
/// disagree with a GPU whose coopmat unit is `unit` (`None` where that tile is unmodelled), on
/// [`exact_inputs`] at m = 64 and k = 512. Each is set under what that unit's rule measures against
/// a plain sum on the host (`plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs`);
/// the measured shares of both are in docs/testing/gpu-tolerance/findings.md, "The RDNA4 cooperative-matrix
/// accumulate" (RDNA3's unit is in "The RDNA3 cooperative-matrix accumulate" there).
fn min_coopmat_rne_disagreement_percent(unit: CoopmatUnit) -> Option<usize> {
    match unit {
        CoopmatUnit::Rdna3 => Some(90),
        CoopmatUnit::Rdna4 => Some(60),
        CoopmatUnit::Xe1 | CoopmatUnit::Unmodelled => None,
    }
}

/// The planted round-to-nearest model: on a device whose coopmat unit is modelled (RDNA3's or
/// RDNA4's WMMA), `native_gemm_f16` modelled as a plain f32 sum (each product rounded, added in
/// order to nearest even) disagrees with the GPU on most outputs of [`exact_inputs`], where the
/// unit's own [`Order`] matches. It shows the floor's model is the unit's, not an f32 accumulate
/// that happens to land near it. Elsewhere it prints SKIPPED: another unit has no model to tell
/// apart.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit() {
    let case = Case::new(DType::F16, 64, 512);
    let stem = expected_stem(&case, true);
    let Some(measured) = order_disagreements(case, stem, &|_| Order::Sequential) else {
        infr_testkit::note_skip(&"the planted round-to-nearest model: no Vulkan device");
        return;
    };
    let d = match measured {
        Ok(d) => d,
        Err(why) => {
            infr_testkit::note_skip(&format_args!(
                "the planted round-to-nearest model: this device does not run `{stem}` ({why})"
            ));
            return;
        }
    };
    let Some(min) = min_coopmat_rne_disagreement_percent(d.unit) else {
        infr_testkit::note_skip(&format_args!(
            "the planted round-to-nearest model on {}: its coopmat unit is unmodelled for `{stem}`",
            d.device
        ));
        return;
    };
    say!(
        "{stem} modelled as a plain f32 sum on {}: {} of {} outputs differ",
        d.device,
        d.differ,
        d.n
    );
    assert!(d.differ * 100 >= d.n * min, "{} of {}", d.differ, d.n);
}

// ─── checks that need no GPU ──────────────────────────────────────────────────────────────────

/// The margin of [`a_wrongly_modelled_order_disagrees_with_the_gpu`], on the host: the sequential
/// and the 64-lane tree sums of its inputs differ bit for bit on most outputs, so a GPU that adds
/// as the lane tree (whatever its compiler does within it) disagrees with the sequential model on
/// as many. Independent of any driver.
#[test]
fn the_sequential_and_lane_tree_sums_of_the_exact_inputs_disagree_on_most_outputs() {
    let (m, k) = (1, 500);
    let inp = exact_inputs(DType::F16, m, k);
    let tree = Order::LaneTree {
        lanes: 64,
        vec: 1,
        split2: false,
    };
    let differ = (0..N)
        .filter(|&o| {
            let terms: Vec<f32> = (0..k).map(|i| inp.x[i] * inp.w[o * k + i]).collect();
            sum_in_order(Order::Sequential, &terms).to_bits()
                != sum_in_order(tree, &terms).to_bits()
        })
        .count();
    say!("sequential and lane tree differ on {differ} of {N} outputs");
    assert!(
        differ * 100 >= N * MIN_ORDER_DISAGREEMENT_PERCENT,
        "{differ} of {N}"
    );
}

/// The margin of [`a_planted_round_to_nearest_model_disagrees_with_a_modelled_coopmat_unit`], on
/// the host: a plain f32 sum and each modelled WMMA accumulate (RDNA3's, RDNA4's) of its inputs
/// differ bit for bit on most outputs, so a GPU that accumulates as the unit does disagrees with
/// the plain model on as many.
#[test]
fn plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs() {
    let (m, k) = (64, 512);
    let inp = exact_inputs(DType::F16, m, k);
    for (name, unit, unit_order) in [
        (
            "RDNA3",
            CoopmatUnit::Rdna3,
            Order::CoopmatRdna3 {
                splits: 1,
                fresh_bk: None,
            },
        ),
        (
            "RDNA4",
            CoopmatUnit::Rdna4,
            Order::CoopmatRdna4 {
                splits: 1,
                fresh_bk: None,
            },
        ),
    ] {
        let mut differ = 0;
        for r in 0..m {
            for o in 0..N {
                let (x, w) = (&inp.x[r * k..(r + 1) * k], &inp.w[o * k..(o + 1) * k]);
                let plain = dot_in_order(Order::Sequential, x, w);
                let modelled = dot_in_order(unit_order, x, w);
                differ += usize::from(plain.to_bits() != modelled.to_bits());
            }
        }
        say!(
            "plain f32 and the {name} coopmat accumulate differ on {differ} of {} outputs",
            m * N
        );
        let min = min_coopmat_rne_disagreement_percent(unit).expect("a modelled unit");
        assert!(differ * 100 >= m * N * min, "{name}: {differ} of {}", m * N);
    }
}

/// The tag a dispatch of `kernel` with `prec` leaves.
fn tag(kernel: &'static str, prec: Option<Precision>) -> DispatchTag {
    DispatchTag {
        phase: Phase::Decode,
        role: infr_core::precision::OpRole::Linear,
        op: "linear",
        graph: 0,
        index: 0,
        part: infr_core::precision::Part::Whole,
        prec,
        rounds: None,
        kv: None,
        kernel,
        router_row: crate::precision_table::is_f32_router_kernel(kernel),
        order: None,
    }
}

#[test]
fn the_table_and_the_harness_name_the_same_cases() {
    // Every kernel a case may dispatch has a row naming one of the harness's case ids.
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            let stem = expected_stem(&case, coopmat);
            let family = family_of(stem).unwrap_or_else(|why| panic!("{}: {why}", case.label()));
            assert!(
                CASE_IDS.contains(&family) || f16_gemv::CASE_IDS.contains(&family),
                "{}: `{stem}` names the case `{family}`, which this harness does not run",
                case.label()
            );
        }
    }
    for case in kq_fma_cases() {
        let stem = case.stem();
        let family = family_of(stem).unwrap_or_else(|why| panic!("{}: {why}", case.label()));
        assert_eq!(
            family,
            "kq_fma_gemm",
            "{}: `{stem}` names `{family}`",
            case.label()
        );
    }
    assert_eq!(
        family_of("splitk_reduce").unwrap(),
        "kq_fma_gemm",
        "splitk_reduce names kq_fma_gemm"
    );
    // Every case id a row names is one the harness runs, and each of the harness's has a row.
    let ids = || {
        CASE_IDS
            .iter()
            .chain(&int8::CASE_IDS)
            .chain(&int8::JOINT_CASE_IDS)
            .chain(&attention::CASE_IDS)
            .chain(&elementwise::CASE_IDS)
            .chain(&moe::CASE_IDS)
            .chain(&moe_mmq::CASE_IDS)
            .chain(&exl3::CASE_IDS)
            .chain(&f16_gemv::CASE_IDS)
            .chain(&float_cm8::CASE_IDS)
            .chain(&recurrent::CASE_IDS)
            .chain(&sg_gemv::CASE_IDS)
            .chain(&kq_gemv::CASE_IDS)
    };
    for row in TABLE {
        if let Some(id) = row.case {
            assert!(
                ids().any(|&known| known == id),
                "a row names the unknown case `{id}`"
            );
        }
    }
    for &id in ids() {
        assert!(
            TABLE.iter().any(|r| r.case == Some(id)),
            "no row names the case `{id}`"
        );
    }
}

#[test]
fn every_case_expects_a_stem_that_is_built_and_declares_a_linear() {
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            let stem = expected_stem(&case, coopmat);
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&stem),
                "{}: `{stem}` is not a built stem",
                case.label()
            );
            let row = row_of(TABLE, stem).unwrap();
            assert!(
                row.allowed
                    .iter()
                    .all(|p| matches!(p, Precision::Linear { .. })),
                "{}: `{stem}`'s row allows an attention precision",
                case.label()
            );
            assert!(
                !row.allowed.is_empty(),
                "{}: `{stem}` declares none",
                case.label()
            );
        }
    }
    for case in kq_fma_cases() {
        let stem = case.stem();
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&stem),
            "{}: `{stem}` is not a built stem",
            case.label()
        );
        let row = row_of(TABLE, stem).unwrap();
        assert_eq!(
            row.allowed,
            &[crate::precision::F32_LINEAR],
            "{}: `{stem}` must allow F32_LINEAR",
            case.label()
        );
    }
    assert!(
        crate::precision_table::BUILT_STEMS.contains(&"splitk_reduce"),
        "splitk_reduce is not a built stem"
    );
}

#[test]
fn the_dispatch_check_names_the_wrong_kernel_and_the_wrong_count() {
    let f32_weight = crate::precision::F32_WEIGHT_LINEAR;
    let f32_linear = crate::precision::F32_LINEAR;
    let ok = [
        tag("native_gemm_fma_f32", Some(f32_weight)),
        tag("copy_buffer", None),
    ];
    assert!(check_dispatch(&ok, "native_gemm_fma_f32").is_ok());
    let wrong = check_dispatch(&ok, "native_gemm_f16").unwrap_err();
    assert!(
        wrong.contains("dispatched `native_gemm_fma_f32`, expected `native_gemm_f16`"),
        "{wrong}"
    );
    let none = check_dispatch(&[tag("copy_buffer", None)], "native_gemm_f16").unwrap_err();
    assert!(none.contains("0 tagged dispatches"), "{none}");
    let two = [
        tag("native_gemm_fma_f32", Some(f32_weight)),
        tag("native_gemm_fma_f16", Some(f32_linear)),
    ];
    assert!(
        check_dispatch(&two, "native_gemm_fma_f32")
            .unwrap_err()
            .contains("2 tagged")
    );
    // A descriptor the kernel's row does not allow is the table's refusal.
    let f16_on_fma = crate::precision_table::TABLE
        .iter()
        .flat_map(|r| r.allowed.iter().copied())
        .find(|p| matches!(p, Precision::Linear { act: Act::F16, .. }))
        .expect("the table has an f16-activation descriptor");
    let refused = check_dispatch(
        &[tag("native_gemm_fma_f32", Some(f16_on_fma))],
        "native_gemm_fma_f32",
    );
    assert!(refused.is_err(), "{refused:?}");
}

#[test]
fn the_reference_rounds_the_operands_its_descriptor_says() {
    let f32_linear = crate::precision::F32_LINEAR;
    let f16_staged = TABLE
        .iter()
        .flat_map(|r| r.allowed.iter().copied())
        .find(|p| {
            matches!(
                p,
                Precision::Linear {
                    act: Act::F16,
                    weight: Weight::F16 { exact: false },
                    ..
                }
            )
        })
        .expect("the table has the staged f16 descriptor");
    // One output, k = 1, N outputs of the same weight value: 1 + 2^-12 is not an f16.
    let x = [1.0f32 + 2f32.powi(-12)];
    let w = vec![1.0f32; N];
    let (exact, _) = reference(&f32_linear, &x, &w, (1, 1)).unwrap();
    assert_eq!(exact[0], f64::from(x[0]), "f32 operands are not rounded");
    let (staged, mag) = reference(&f16_staged, &x, &w, (1, 1)).unwrap();
    assert_eq!(staged[0], 1.0, "an f16 activation is rounded to f16");
    assert_eq!(mag[0], 1.0);
}

#[test]
fn a_narrow_store_adds_one_ulp_of_its_type() {
    // f16 spacing at 1.0 is 2^-10, at 2048 it is 2; bf16 at 1.0 is 2^-7.
    assert_eq!(store_ulp(Store::F16, 1.0), 2f64.powi(-10));
    assert_eq!(store_ulp(Store::F16, 2048.0), 2.0);
    assert_eq!(store_ulp(Store::Bf16, 1.0), 2f64.powi(-7));
    assert_eq!(
        store_ulp(Store::F16, -1.0),
        2f64.powi(-10),
        "the sign is not the spacing"
    );
    // Past f16's largest value the spacing is the one below it, not infinity.
    assert!(store_ulp(Store::F16, 65504.0).is_finite());
    let f32_row = row_of(TABLE, "native_gemm_fma_f32").unwrap();
    assert_eq!(
        slack(f32_row, 100.0),
        0.0,
        "an f32 kernel stores no narrow type"
    );
    let f16_row = Row {
        narrow: &[Store::F16],
        ..*f32_row
    };
    assert_eq!(slack(&f16_row, 100.0), 2f64.powi(-4));
}

/// A host sum of `x · wᵀ` over `inp` in f32, one lane, each partial sum rounded by `acc` (the
/// identity for f32).
fn host_sum(inp: &Inputs, (m, k): (usize, usize), acc: fn(f32) -> f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(m * N);
    for r in 0..m {
        for o in 0..N {
            let mut sum = 0.0f32;
            for (a, b) in inp.x[r * k..(r + 1) * k]
                .iter()
                .zip(&inp.w[o * k..(o + 1) * k])
            {
                sum = acc(sum + a * b);
            }
            out.push(sum);
        }
    }
    out
}

/// The floor is what a sequential f32 host sum measures: the one `host_floor` returns equals the
/// RMS ratio of a plain element-order sum scored on its own, and sits well under the f16 case's.
#[test]
fn the_floor_is_what_the_sequential_host_f32_sum_measures() {
    for (m, k) in [(64, 512), (4, 512), (64, LONG_K)] {
        let inp = inputs(DType::F32, m, k, false);
        let prec = crate::precision::F32_LINEAR;
        let (want, mag) = reference(&prec, &inp.x, &inp.w, (m, k)).unwrap();
        let floor = host_floor(
            Order::Sequential,
            &prec,
            &inp.x,
            &inp.w,
            (m, k),
            &want,
            &mag,
        )
        .unwrap();
        let measured = bound::score(&host_sum(&inp, (m, k), |v| v), &want, &mag, k, &|_| 0.0);
        assert_eq!(floor, measured.rms_ratio, "m={m} k={k}");
        assert!(floor > 0.0, "m={m} k={k}: a sum of this length rounds");
        measured
            .with_floor(floor)
            .verdict()
            .unwrap_or_else(|why| panic!("m={m} k={k}: {why}"));
    }
}

/// And the check has teeth on the same inputs: the same sum with every partial sum rounded to f16
/// (an accumulator one precision down) is far over the floor's multiple.
#[test]
fn an_f16_accumulation_fails_the_check_on_the_same_inputs() {
    let (m, k) = (64, 512);
    let mut inp = inputs(DType::F32, m, k, false);
    // Scaled down so the partial sums stay inside f16's range: an overflow to inf would pass any
    // check and say nothing about rounding.
    inp.x.iter_mut().for_each(|v| *v *= 1e-3);
    let prec = crate::precision::F32_LINEAR;
    let (want, mag) = reference(&prec, &inp.x, &inp.w, (m, k)).unwrap();
    let floor = host_floor(
        Order::Sequential,
        &prec,
        &inp.x,
        &inp.w,
        (m, k),
        &want,
        &mag,
    )
    .unwrap();
    let got = host_sum(&inp, (m, k), |v| emulate::round(Round::F16, v));
    assert!(got.iter().all(|v| v.is_finite()), "the f16 sum overflowed");
    let score = bound::score(&got, &want, &mag, k, &|_| 0.0).with_floor(floor);
    assert!(score.verdict().is_err(), "{score}");
    let over = score.rms_ratio / score.rms_limit();
    say!(
        "f16 accumulation: RMS {:.2} is {over:.1}x the limit ({score})",
        score.rms_ratio
    );
    // Far above the limit, not just over it: the multiple of 2 must tell a correct kernel from
    // an f16 accumulator by orders of magnitude.
    assert!(over >= 100.0, "{score}");
}

/// Every kernel a case expects has a reduction order, and the orders sum exactly where the sum is
/// exact (small integers) and differ from one another where rounding shows. The coopmat
/// accumulates are held to the exact sum of non-negative integers only: RDNA3's puts a fixed offset
/// on each negative addend and RDNA4's floors them, so each sums signed ones inexactly by design,
/// and their operands are f16, so the hard case's `1e7` is out of their range. How they differ
/// from a plain f32 sum is
/// `plain_f32_and_the_coopmat_accumulates_disagree_on_most_exact_inputs`.
#[test]
fn every_expected_stem_has_a_reduction_order_and_the_orders_are_sums() {
    for coopmat in [false, true] {
        for case in cases(coopmat) {
            for unit in [
                CoopmatUnit::Rdna3,
                CoopmatUnit::Rdna4,
                CoopmatUnit::Xe1,
                CoopmatUnit::Unmodelled,
            ] {
                order_of(expected_stem(&case, coopmat), unit, 1);
            }
        }
    }
    for case in kq_fma_cases() {
        assert_eq!(
            order_of(case.stem(), CoopmatUnit::Unmodelled, case.splits),
            Order::BlockedFma {
                splits: case.splits
            }
        );
    }
    let orders = [
        Order::Sequential,
        Order::LaneTree {
            lanes: 64,
            vec: 1,
            split2: false,
        },
        Order::LaneTree {
            lanes: 64,
            vec: 4,
            split2: false,
        },
        Order::LaneTree {
            lanes: 64,
            vec: 4,
            split2: true,
        },
        Order::Dot8,
    ];
    for k in [512usize, LONG_K] {
        let ints: Vec<f32> = (0..k).map(|i| (i % 7) as f32 - 3.0).collect();
        let exact: f32 = ints.iter().sum();
        for order in orders {
            assert_eq!(sum_in_order(order, &ints), exact, "{order:?} k={k}");
        }
        let naturals: Vec<f32> = (0..k).map(|i| (i % 7) as f32).collect();
        let ones = vec![1.0f32; k];
        for splits in [1, 8] {
            for fresh_bk in [None, Some(16), Some(SPLIT_K_TILE_BK)] {
                for order in [
                    Order::CoopmatRdna3 { splits, fresh_bk },
                    Order::CoopmatRdna4 { splits, fresh_bk },
                    Order::CoopmatXe1 { splits, fresh_bk },
                ] {
                    assert_eq!(
                        dot_in_order(order, &naturals, &ones),
                        naturals.iter().sum::<f32>(),
                        "{order:?} k={k}"
                    );
                }
            }
            let fma_order = Order::BlockedFma { splits };
            assert_eq!(
                dot_in_order(fma_order, &ints, &ones),
                exact,
                "{fma_order:?} k={k}"
            );
        }
        // The kq_fma tile's order is one fused lane over 32-element blocks, not one running sum.
        let big: Vec<f32> = (0..k)
            .map(|i| {
                if i == 0 {
                    1.0e7
                } else {
                    1.0 + (i % 13) as f32 * 3e-2
                }
            })
            .collect();
        let blocked = dot_in_order(Order::BlockedFma { splits: 1 }, &big, &ones);
        let one_lane = Order::LaneBlocks {
            lanes: 1,
            fused: true,
        };
        assert_eq!(blocked, dot_in_order(one_lane, &big, &ones));
        assert_ne!(blocked, sum_in_order(Order::Sequential, &big), "k={k}");
        // A big term in the first lane and small ones after it: the orders round differently.
        let mut hard: Vec<f32> = (0..k).map(|i| 1.0 + (i % 13) as f32 * 1e-3).collect();
        hard[0] = 1.0e7;
        let sums: Vec<u32> = orders
            .iter()
            .map(|&o| sum_in_order(o, &hard).to_bits())
            .collect();
        assert!(
            sums.iter().any(|&b| b != sums[0]),
            "k={k}: every order summed the hard case alike"
        );
    }
}

/// The split-K form of a coopmat unit's dot product `dot` is each K range's accumulate from zero,
/// the partials then added in f32 in order. Two splits of 128 are the two 64-long halves; two
/// splits of 192 are 128 and 64, since a range is rounded up to the tile's K (`SPLIT_K_TILE_BK`),
/// not 96 and 96. Every row of operands sums so, and some row tells the ranges apart: a unit can
/// round one row's sums alike.
fn assert_split_k_sums_its_ranges_partials_in_order(dot: fn(&[f32], &[f32], usize) -> f32) {
    const ROWS: usize = 8;
    const K: usize = 192;
    let inp = inputs(DType::F16, ROWS, K, false);
    let split_at = |x: &[f32], w: &[f32], at: usize| {
        (dot(&x[..at], &w[..at], 1) + dot(&x[at..], &w[at..], 1)).to_bits()
    };
    let w = &inp.w[..K];
    let (mut one_range_differs, mut split_at_96_differs) = (0, 0);
    for row in inp.x.chunks(K) {
        let x: Vec<f32> = row.iter().map(|&v| emulate::round(Round::F16, v)).collect();
        let (xs, ws) = (&x[..128], &w[..128]);
        assert_eq!(dot(xs, ws, 2).to_bits(), split_at(xs, ws, 64));
        one_range_differs += usize::from(dot(xs, ws, 1).to_bits() != split_at(xs, ws, 64));
        assert_eq!(dot(&x, w, 2).to_bits(), split_at(&x, w, 128));
        split_at_96_differs += usize::from(split_at(&x, w, 128) != split_at(&x, w, 96));
    }
    assert_ne!(one_range_differs, 0, "one range accumulates as two do");
    assert_ne!(split_at_96_differs, 0, "a split at 96 sums as one at 128");
}

#[test]
fn the_rdna3_coopmat_split_k_sums_its_ranges_partials_in_order() {
    assert_split_k_sums_its_ranges_partials_in_order(coopmat_rdna3_dot);
}

#[test]
fn the_rdna4_coopmat_split_k_sums_its_ranges_partials_in_order() {
    assert_split_k_sums_its_ranges_partials_in_order(coopmat_rdna4_dot);
}

#[test]
fn the_xe1_coopmat_split_k_sums_its_ranges_partials_in_order() {
    assert_split_k_sums_its_ranges_partials_in_order(coopmat_xe1_dot);
}

/// The coopmat unit of each architecture bucket: `AmdRdna3`, `AmdRdna4` and `IntelXe1` each have
/// their own model, every other bucket is unmodelled.
#[test]
fn the_coopmat_unit_follows_the_architecture_bucket() {
    use crate::tuning::{arch_from_name, arch_name};
    assert_eq!(CoopmatUnit::of("AmdRdna3"), CoopmatUnit::Rdna3);
    assert_eq!(CoopmatUnit::of("AmdRdna4"), CoopmatUnit::Rdna4);
    assert_eq!(CoopmatUnit::of("IntelXe1"), CoopmatUnit::Xe1);
    for name in ["Other", "AmdGcn", "AmdRdna2", "IntelXe2", "NvidiaAda"] {
        let arch = arch_from_name(name).expect("a real bucket name");
        assert_eq!(
            CoopmatUnit::of(arch_name(arch)),
            CoopmatUnit::Unmodelled,
            "{name}"
        );
    }
}

/// The `BK` declarations of the built stem `stem`: its source preprocessed with the arguments
/// the build script builds it with, so the defines that pick the tile are the build's.
fn built_bk_decls(stem: &str) -> Vec<String> {
    let args = crate::precision_table::BUILT_ARGS
        .iter()
        .find(|(s, _)| *s == stem)
        .unwrap_or_else(|| panic!("no built stem {stem}"))
        .1;
    let text = crate::shader_scan::preprocess(args);
    let code = text.split_whitespace().collect::<Vec<_>>().join(" ");
    code.match_indices("const uint BK =")
        .map(|(at, decl)| {
            let value = &code[at + decl.len()..];
            value[..value.find(';').expect("a declaration ends")]
                .trim()
                .to_string()
        })
        .collect()
}

/// [`SPLIT_K_TILE_BK`] is the `BK` the split-K stem is compiled with.
#[test]
fn the_split_k_tile_bk_is_the_built_kernels() {
    const STEM: &str = "native_gemm_warp_f16_sk";
    assert_eq!(
        built_bk_decls(STEM),
        [format!("{SPLIT_K_TILE_BK}u")],
        "`{STEM}` declares another BK"
    );
}

/// Each [`FRESH_ACC_BK`] entry is the `BK` its `_fa` twin is compiled with (and the plain tile's
/// own): the run length the fresh-accumulator model cuts K by is the built kernel's tile.
#[test]
fn the_fresh_accumulator_runs_are_the_built_kernels_bk() {
    for &(stem, bk) in FRESH_ACC_BK {
        for built in [stem.to_string(), format!("{stem}{FRESH_ACC_SUFFIX}")] {
            assert_eq!(
                built_bk_decls(&built),
                [format!("{bk}u")],
                "`{built}` declares another BK than the model's {bk}"
            );
        }
    }
}

/// A fresh-accumulator dot product is each run's plain dot from zero, the runs added in f32 first
/// to last within a split-K range and the ranges' sums added in order, on every unit: checked
/// against that sum written out over slices, on inputs whose runs differ.
#[test]
fn the_fresh_accumulator_dot_sums_its_runs_in_order() {
    let k = 4 * SPLIT_K_TILE_BK;
    let mut rng = Lcg::new(0xfa);
    let mut values = || -> Vec<f32> {
        (0..k)
            .map(|_| emulate::round(Round::F16, rng.value(false, 3.0)))
            .collect()
    };
    let (x, w) = (values(), values());
    for (unit, dot) in [
        (
            "RDNA3",
            coopmat_rdna3_dot as fn(&[f32], &[f32], usize) -> f32,
        ),
        ("RDNA4", coopmat_rdna4_dot),
        ("Xe1", coopmat_xe1_dot),
    ] {
        for (splits, bk) in [(1, 16), (1, 32), (2, 32), (4, 64)] {
            let range = k / splits;
            let by_hand = (0..splits).fold(0.0f32, |total, s| {
                let runs = (s * range..(s + 1) * range)
                    .step_by(bk)
                    .fold(0.0f32, |acc, at| {
                        acc + dot(&x[at..at + bk], &w[at..at + bk], 1)
                    });
                total + runs
            });
            assert_eq!(
                coopmat_fresh_acc_dot(dot, &x, &w, splits, bk).to_bits(),
                by_hand.to_bits(),
                "{unit} splits={splits} bk={bk}"
            );
        }
        // Runs of 16 differ from the unit's plain dot on these inputs, so the cut is not a no-op.
        assert_ne!(
            coopmat_fresh_acc_dot(dot, &x, &w, 1, 16).to_bits(),
            dot(&x, &w, 1).to_bits(),
            "{unit}"
        );
    }
}

/// A fresh-accumulator twin of a coopmat GEMM takes the order of its plain tile in runs of the
/// tile's BK, on each modelled unit, and a unit with no model stays sequential; a twin of a kernel
/// with no run length is refused.
#[test]
fn a_fresh_accumulator_twin_takes_its_plain_tiles_order_in_runs_of_its_bk() {
    for &(stem, bk) in FRESH_ACC_BK {
        let twin = format!("{stem}{FRESH_ACC_SUFFIX}");
        for device_splits in [1, 8] {
            // Only the split-K tiles read the device's split count.
            let splits = if stem.contains("_sk") {
                device_splits
            } else {
                1
            };
            assert_eq!(
                order_of(&twin, CoopmatUnit::Rdna3, device_splits),
                Order::CoopmatRdna3 {
                    splits,
                    fresh_bk: Some(bk)
                }
            );
            assert_eq!(
                order_of(&twin, CoopmatUnit::Rdna4, device_splits),
                Order::CoopmatRdna4 {
                    splits,
                    fresh_bk: Some(bk)
                }
            );
            assert_eq!(
                order_of(stem, CoopmatUnit::Rdna4, device_splits),
                Order::CoopmatRdna4 {
                    splits,
                    fresh_bk: None
                },
                "{stem}"
            );
        }
        assert_eq!(
            order_of(&twin, CoopmatUnit::Unmodelled, 1),
            Order::Sequential
        );
    }
    assert!(
        std::panic::catch_unwind(|| order_of("native_gemv_f16_anyk_fa", CoopmatUnit::Rdna4, 1))
            .is_err()
    );
}

/// [`linear_run_config`] pins `gemm.float_coopmat = true` (and plain `gemm.coopmat_fresh_acc =
/// false` unless the case or env asks for `_fa`) when `!op.no_coopmat`, overriding the RDNA3 and
/// RDNA4 device rows that turn float coopmat off or fresh-acc on, while [`FRESH_ACC`] still flips
/// `gemm.coopmat_fresh_acc = true` and `without_coopmat()` still masks `coopmat` off.
#[test]
fn linear_run_config_pins_float_coopmat_on_rdna3_and_rdna4_fixtures() {
    let to_op = |case: Case| LinearRun {
        dtype: case.dtype,
        m: case.m,
        k: case.k,
        n: N,
        w_off: 0,
        no_coopmat: case.no_coopmat,
        tune: case.tune,
    };
    for id in ["rx7900xtx-radv", "rx9060xt-radv", "rx9060xt-amdwin"] {
        let facts = crate::tuning::tests::fixture(id);
        let plain_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512)),
            false,
        );
        let plain = crate::tuning::resolve::resolve(&facts, &plain_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            plain.gemm_float_coopmat,
            "{id}: plain coopmat case must pin gemm.float_coopmat = true"
        );
        assert!(
            !plain.gemm_coopmat_fresh_acc,
            "{id}: plain coopmat case must pin gemm.coopmat_fresh_acc = false"
        );

        let fa_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512).tuned(FRESH_ACC)),
            false,
        );
        let fa = crate::tuning::resolve::resolve(&facts, &fa_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            fa.gemm_float_coopmat,
            "{id}: FRESH_ACC case must pin gemm.float_coopmat = true"
        );
        assert!(
            fa.gemm_coopmat_fresh_acc,
            "{id}: FRESH_ACC case must override gemm.coopmat_fresh_acc = true"
        );

        let fma_cfg = linear_run_config(
            infr_core::config::Config::default(),
            &to_op(Case::new(DType::F16, 64, 512).without_coopmat()),
            false,
        );
        assert!(
            !fma_cfg.kernels.vulkan.coopmat,
            "{id}: without_coopmat must mask coopmat off"
        );

        let mut env_true = infr_core::config::Config::default();
        env_true
            .kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: FRESH_ACC_KEY.into(),
                value: "true".into(),
                level: infr_core::config::TuneLevel::Env,
            });
        let plain_env_true_cfg =
            linear_run_config(env_true, &to_op(Case::new(DType::F16, 64, 512)), false);
        let plain_env_true = crate::tuning::resolve::resolve(&facts, &plain_env_true_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            plain_env_true.gemm_coopmat_fresh_acc,
            "{id}: Env gemm.coopmat_fresh_acc=true on a plain case must resolve true"
        );

        let mut env_false = infr_core::config::Config::default();
        env_false
            .kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: FRESH_ACC_KEY.into(),
                value: "false".into(),
                level: infr_core::config::TuneLevel::Env,
            });
        let fa_env_false_cfg = linear_run_config(
            env_false,
            &to_op(Case::new(DType::F16, 64, 512).tuned(FRESH_ACC)),
            false,
        );
        let fa_env_false = crate::tuning::resolve::resolve(&facts, &fa_env_false_cfg)
            .expect("resolves")
            .tuning;
        assert!(
            fa_env_false.gemm_coopmat_fresh_acc,
            "{id}: FRESH_ACC Code pin must override Env gemm.coopmat_fresh_acc=false"
        );
    }
}
