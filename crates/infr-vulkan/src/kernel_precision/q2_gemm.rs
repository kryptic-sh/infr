//! The `Q2_0` and `PQ2_0` coopmat prefill GEMMs: the 64x64 `native_gemm_{q2_0,pq2_0}` tile and the
//! warp tiles `gemm.q2_warp` selects, each warp tile with and without the fresh accumulators, held
//! to the f64 product of the decoded weight and the f16 activations, with the floor of the unit's
//! accumulate order.

use super::{
    LinearRun, Run, W_DECADES, X_DECADES, assert_built_stems_are_cased, check_dispatch,
    host_floor_n, operands::Lcg, order_of, reference_n, run_linear, slack,
};
use crate::precision_table::{TABLE, row_of};
use infr_core::emulate::order::Order;
use infr_core::tensor::DType;
use infr_testkit::bound::{self, Score};

/// The `[n, k]` weight's decoded values and its blocks: one f16 scale, then 2-bit codes.
fn q2_weight(dtype: DType, n: usize, k: usize) -> (Vec<f32>, Vec<u8>) {
    let qk = if dtype == DType::Pq2_0 { 128 } else { 64 };
    let mut rng = Lcg::new(0x92u64 ^ (n * 131 + k) as u64 ^ dtype as u64);
    let (mut w, mut bytes) = (Vec::with_capacity(n * k), Vec::new());
    for block in 0..n * k / qk {
        let d = half::f16::from_f32(rng.value(true, W_DECADES));
        // An all-zero block (code 1) and one with an outlier scale.
        let zero = block == k / qk + 1;
        let d = if block == 2 * (k / qk) {
            half::f16::from_f32(1024.0)
        } else {
            d
        };
        bytes.extend_from_slice(&d.to_bits().to_le_bytes());
        for _ in 0..qk / 4 {
            let byte = if zero { 0x55 } else { rng.bits() as u8 };
            bytes.push(byte);
            for j in 0..4 {
                let q = (byte >> (2 * j)) & 3;
                w.push((f32::from(q) - 1.0) * d.to_f32());
            }
        }
    }
    (w, bytes)
}

/// Activations: seeded over [`X_DECADES`] decades, with an all-zero block of 32 and an outlier.
fn activations(m: usize, k: usize) -> Vec<f32> {
    let mut rng = Lcg::new(0x5eed ^ (m * 131 + k) as u64);
    let mut x: Vec<f32> = (0..m * k).map(|_| rng.value(false, X_DECADES)).collect();
    let zero_row = m.min(2) - 1;
    x[zero_row * k + 32..zero_row * k + 64].fill(0.0);
    x[7] = 4096.0;
    x
}

fn format_name(dtype: DType) -> &'static str {
    if dtype == DType::Q2_0 {
        "q2_0"
    } else {
        "pq2_0"
    }
}

/// The kernel of the case whose tile suffix is `tile`: the 64x64 tile where it is empty.
fn stem(dtype: DType, tile: &str) -> String {
    let fmt = format_name(dtype);
    if tile.is_empty() {
        format!("native_gemm_{fmt}")
    } else {
        format!("native_gemm_warp_{fmt}{tile}")
    }
}

type Pins = &'static [(&'static str, &'static str)];

// Every list pins the int8 coopmat tier off: where a table row turns it on, it takes these
// shapes ahead of both the 64x64 tile and the warp tiles.
const PLAIN: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "false"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const N128: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "false"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const N128_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "false"),
    ("gemm.coopmat_fresh_acc", "true"),
];
const SK: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "8"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const SK_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "8"),
    ("gemm.coopmat_fresh_acc", "true"),
];
const WIDE: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "true"),
    ("gemm_warp.wide_min_grid", "0"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const WIDE_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.quant_coopmat", "true"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "true"),
    ("gemm_warp.wide_min_grid", "0"),
    ("gemm.coopmat_fresh_acc", "true"),
];

/// `(m, n, tuning pins, tile suffix)`, each run at every `K` of [`KS`].
const CASES: [(usize, usize, Pins, &str); 12] = [
    (64, 128, PLAIN, ""),
    (64, 128, N128, "_n128_ag"),
    (64, 128, N128_FA, "_n128_ag_fa"),
    // A ragged last row chunk over several column tiles.
    (130, 256, N128, "_n128_ag"),
    (130, 256, N128_FA, "_n128_ag_fa"),
    (64, 128, SK, "_sk_ag"),
    (64, 128, SK_FA, "_sk_ag_fa"),
    (130, 256, SK, "_sk_ag"),
    (130, 256, SK_FA, "_sk_ag_fa"),
    (64, 256, PLAIN, ""),
    (64, 256, WIDE, "_ag"),
    (64, 256, WIDE_FA, "_ag_fa"),
];

/// The `K` of the cases: deep enough for split-K.
const KS: [usize; 2] = [4096, 12288];

/// One `[m, k]` by `[n, k]` Linear through the adapter's route under `tune`; `None` without a
/// device that runs cooperative matrices.
fn q2_run(
    dtype: DType,
    (m, k, n): (usize, usize, usize),
    x: &[f32],
    bytes: &[u8],
    tune: Pins,
) -> Option<Run> {
    let op = LinearRun {
        dtype,
        m,
        k,
        n,
        w_off: 0,
        no_coopmat: false,
        tune,
    };
    let r = run_linear(&op, x, bytes);
    match &r {
        None => infr_testkit::note_skip(&"q2_gemm_coopmat: no Vulkan device"),
        Some(r) if !r.coopmat => {
            infr_testkit::note_skip(&format_args!("q2_gemm_coopmat on {}: no coopmat", r.device));
            return None;
        }
        Some(_) => {}
    }
    r
}

/// The score of `r`, the `expect` tile's output for `[m, k]` activations and `[n, k]` decoded
/// weight, against the f64 reference with the floor of the unit's accumulate order. An error
/// names a dispatch that is not `expect`.
fn q2_score(
    r: &Run,
    expect: &str,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
) -> Result<(Score, Order), String> {
    let (prec, row) = check_dispatch(&r.tags, expect)?;
    let order = order_of(expect, r.unit, r.splits);
    let (want, mag) = reference_n(&prec, x, w, (m, k, n))?;
    let floor = host_floor_n(order, &prec, x, w, (m, k, n), &want, &mag)?;
    let score = bound::score(&r.got, &want, &mag, k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}

/// Every built `Q2_0` / `PQ2_0` coopmat GEMM has a case, and its row names this family.
#[test]
fn every_built_q2_coopmat_gemm_has_a_case() {
    let cased: Vec<&'static str> = [DType::Q2_0, DType::Pq2_0]
        .iter()
        .flat_map(|&d| CASES.iter().map(move |c| &*stem(d, c.3).leak()))
        .collect();
    for name in &cased {
        assert_eq!(
            row_of(TABLE, name).expect("a row").case,
            Some("q2_gemm_coopmat"),
            "{name}"
        );
    }
    assert_built_stems_are_cased(
        |s| {
            matches!(s, "native_gemm_q2_0" | "native_gemm_pq2_0")
                || ((s.starts_with("native_gemm_warp_q2_0_")
                    || s.starts_with("native_gemm_warp_pq2_0_"))
                    && !s.ends_with("_res")
                    && !s.ends_with("_srow")
                    // `_cm8` is the 8x8x16 Intel Arc/Xe2 XMX tier (`case: None` in
                    // `precision_table`), not exercised by the 16x16x16 `q2_gemm_coopmat` suite.
                    && !s.ends_with("_cm8"))
        },
        cased,
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn q2_gemm_coopmat_matches_its_emulation() {
    let mut failures = Vec::new();
    let mut ran = 0;
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        for k in KS {
            for (m, n, tune, tile) in CASES {
                let expect = stem(dtype, tile);
                let x = activations(m, k);
                let (w, bytes) = q2_weight(dtype, n, k);
                let Some(r) = q2_run(dtype, (m, k, n), &x, &bytes, tune) else {
                    return;
                };
                let label = format!("{dtype:?} m={m} n={n} k={k}");
                let (score, order) = match q2_score(&r, &expect, &x, &w, (m, k, n)) {
                    Ok(v) => v,
                    Err(why) => {
                        failures.push(format!("{label} {expect}: {why}"));
                        continue;
                    }
                };
                ran += 1;
                let verdict = score.verdict();
                say!(
                    "q2_gemm_coopmat {label:<30} {expect:<36} {} {score}; floor order {order:?}",
                    if verdict.is_ok() { "PASS" } else { "FAIL" }
                );
                if let Err(why) = verdict {
                    failures.push(format!("{label} {expect}: {why}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(ran > 0, "nothing ran");
}

/// A warp tile that reads the next 128-column tile's weights, or skips one 64-element k block,
/// is over its bound, with and without split-K. Neither needs a broken shader: the first is what
/// the unmodified kernel returns on a weight with its column tiles rotated, the second what it
/// returns on activations whose columns of that block are zero. Each output passes against the
/// operands it did run on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_q2_warp_tile_offset_or_dropped_k_block_exceeds_the_bound() {
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        for (tune, tile) in [(N128, "_n128_ag"), (SK, "_sk_ag")] {
            let (m, k, n) = (64usize, 4096usize, 256usize);
            let expect = stem(dtype, tile);
            let x = activations(m, k);
            let (w, bytes) = q2_weight(dtype, n, k);

            let (mut w_off, mut bytes_off) = (w.clone(), bytes.clone());
            w_off.rotate_left(128 * k);
            bytes_off.rotate_left(bytes.len() / n * 128);
            let mut x_dropped = x.clone();
            for row in x_dropped.chunks_mut(k) {
                row[64..128].fill(0.0);
            }
            for (fault, ran_x, ran_w, ran_bytes) in [
                ("a wrong tile offset", &x, &w_off, &bytes_off),
                ("a dropped k block", &x_dropped, &w, &bytes),
            ] {
                let Some(r) = q2_run(dtype, (m, k, n), ran_x, ran_bytes, tune) else {
                    return;
                };
                let score = |x: &[f32], w: &[f32]| {
                    q2_score(&r, &expect, x, w, (m, k, n)).expect("dispatch").0
                };
                let err = score(&x, &w)
                    .verdict()
                    .expect_err("the fault must exceed the bound");
                say!("planted {fault} ({expect}), caught: {err}");
                assert!(
                    err.contains("its bound"),
                    "caught by the bound itself: {err}"
                );
                score(ran_x, ran_w)
                    .verdict()
                    .expect("the same output is right for the operands it ran on");
            }
        }
    }
}
