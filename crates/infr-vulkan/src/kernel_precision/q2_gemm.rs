//! The Q2_0 and PQ2_0 coopmat prefill GEMMs: the 64x64 `native_gemm_{q2_0,pq2_0}` tile and the
//! warp tiles `gemm.q2_warp` selects, each with and without the fresh accumulators, held to the
//! f64 product of the decoded weight and the f16 activations; the warp tiles against the 64x64
//! one bit for bit where neither splits K, loosely where one does; and planted faults that must
//! go over the bound.

use infr_core::DType;

use super::{
    check_dispatch, fresh_acc_bk, host_floor_n, reference_n, run_linear, slack, CoopmatUnit, Lcg,
    LinearRun, Run, W_DECADES, X_DECADES,
};
use crate::precision_table::{row_of, TABLE};
use infr_core::emulate::order::Order;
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

/// One `[m, k]` by `[n, k]` Linear through the adapter's route under `tune`.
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
        None => say!("SKIPPED q2_gemm_coopmat: no Vulkan device"),
        Some(r) if !r.coopmat => {
            say!("SKIPPED q2_gemm_coopmat on {}: no coopmat", r.device);
            return None;
        }
        Some(_) => {}
    }
    r
}

/// The score of `got`, the `expect` tile's output for `[m, k]` activations and `[n, k]` decoded
/// weight, against the f64 reference with the floor of the unit's accumulate order. An error
/// names a dispatch that is not `expect`.
#[allow(clippy::too_many_arguments)]
fn q2_score(
    r: &Run,
    got: &[f32],
    expect: &str,
    x: &[f32],
    w: &[f32],
    (m, k, n): (usize, usize, usize),
    splits: usize,
    fresh_bk: Option<usize>,
) -> Result<(Score, Order), String> {
    let (prec, _) = check_dispatch(&r.tags, expect)?;
    let order = match r.unit {
        CoopmatUnit::Rdna3 => Order::CoopmatRdna3 { splits, fresh_bk },
        CoopmatUnit::Rdna4 => Order::CoopmatRdna4 { splits, fresh_bk },
        CoopmatUnit::Unmodelled => Order::Sequential,
    };
    let (want, mag) = reference_n(&prec, x, w, (m, k, n)).expect("reference");
    let floor = host_floor_n(order, &prec, x, w, (m, k, n), &want, &mag).expect("floor");
    let row = row_of(TABLE, expect).expect("row");
    let score = bound::score(got, &want, &mag, k, &|v| slack(row, v)).with_floor(floor);
    Ok((score, order))
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

// Every list pins the int8 coopmat tier off: where a table row turns it on, it takes these
// shapes ahead of both the 64x64 tile and the warp tiles.
const PLAIN: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "false"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const N128: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const N128_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm.coopmat_fresh_acc", "true"),
];
const SK: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const SK_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("gemm.coopmat_fresh_acc", "true"),
];
const WIDE: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "true"),
    ("gemm_warp.wide_min_grid", "0"),
    ("gemm.coopmat_fresh_acc", "false"),
];
const WIDE_FA: Pins = &[
    ("gemm_i8cm_kq.enabled", "false"),
    ("gemm.q2_warp", "true"),
    ("split_k.max_splits", "1"),
    ("gemm_warp.wide_tile", "true"),
    ("gemm_warp.wide_min_grid", "0"),
    ("gemm.coopmat_fresh_acc", "true"),
];

/// `(m, n, tuning pins, tile suffix)`.
type Case = (usize, usize, Pins, &'static str);
type Pins = &'static [(&'static str, &'static str)];

#[test]
#[ignore = "requires a Vulkan GPU"]
fn q2_gemm_coopmat_matches_its_emulation() {
    let mut failures = Vec::new();
    let mut ran = 0;
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        let fmt = format_name(dtype);
        for k in [4096usize, 12288] {
            // The `_fa` twins the row ships also run a ragged chunk over two column tiles.
            let cases: [Case; 11] = [
                (64, 128, PLAIN, ""),
                (64, 128, N128, "_n128_ag"),
                (64, 128, N128_FA, "_n128_ag_fa"),
                (130, 128, N128, "_n128_ag"),
                (130, 256, N128_FA, "_n128_ag_fa"),
                (64, 128, SK, "_sk_ag"),
                (64, 128, SK_FA, "_sk_ag_fa"),
                (130, 256, SK_FA, "_sk_ag_fa"),
                (64, 256, PLAIN, ""),
                (64, 256, WIDE, "_ag"),
                (64, 256, WIDE_FA, "_ag_fa"),
            ];
            let mut plain: Vec<(usize, usize, Vec<f32>)> = Vec::new();
            for (m, n, tune, tile) in cases {
                let expect = if tile.is_empty() {
                    format!("native_gemm_{fmt}")
                } else {
                    format!("native_gemm_warp_{fmt}{tile}")
                };
                let fresh_bk = expect.strip_suffix("_fa").map(fresh_acc_bk);
                let x = activations(m, k);
                let (w, bytes) = q2_weight(dtype, n, k);
                let Some(r) = q2_run(dtype, (m, k, n), &x, &bytes, tune) else {
                    return;
                };
                let label = format!("{dtype:?} m={m} n={n} k={k}");
                let splits = if tile.starts_with("_sk") { r.splits } else { 1 };
                let scored = q2_score(&r, &r.got, &expect, &x, &w, (m, k, n), splits, fresh_bk);
                let (score, order) = match scored {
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
                if tile.is_empty() {
                    plain.push((m, n, r.got.clone()));
                } else if let Some((_, _, p)) =
                    plain.iter().find(|(pm, pn, _)| *pm == m && *pn == n)
                {
                    say!(
                        "    {} of {} outputs differ from the plain tile",
                        differing(p, &r.got),
                        p.len()
                    );
                }
                if let Err(why) = verdict {
                    failures.push(format!("{label} {expect}: {why}"));
                }
            }
        }
    }
    assert!(ran > 0, "nothing ran");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The columns of a split-K cell of [`q2_warp_tiles_match_the_plain_tile_at_prefill_shapes`]
/// that are held to the f64 reference: the whole output would cost minutes per cell there. The
/// rest are compared with the 64x64 tile under [`LOOSE_COLUMN_BOUND`].
const SCORED_COLUMNS: usize = 256;

/// How far a split-K output column may sit from the 64x64 tile's, as the RMS of the difference
/// over the RMS of the column: far above what a different summation order costs, far below what
/// a column tile reading the wrong weights, or a k range dropped, does.
const LOOSE_COLUMN_BOUND: f64 = 1e-2;

/// The worst column of `got` against `want`, both `[m, n]` row-major: the RMS of the difference
/// over the RMS of `want`'s column, infinite where a zero column is not matched exactly.
fn worst_column(got: &[f32], want: &[f32], n: usize) -> f64 {
    let mut diff = vec![0.0f64; n];
    let mut size = vec![0.0f64; n];
    for (g, w) in got.chunks(n).zip(want.chunks(n)) {
        for (j, (&g, &w)) in g.iter().zip(w).enumerate() {
            diff[j] += (f64::from(g) - f64::from(w)).powi(2);
            size[j] += f64::from(w).powi(2);
        }
    }
    diff.iter()
        .zip(&size)
        .map(|(&d, &s)| if d == 0.0 { 0.0 } else { (d / s).sqrt() })
        // `f64::max` would drop a NaN; a NaN column stays the worst.
        .fold(0.0, |worst: f64, r: f64| {
            if worst.is_nan() || r <= worst {
                worst
            } else {
                r
            }
        })
}

/// At the prefill shapes of a 4096-wide model, the warp tile `gemm.q2_warp` routes to returns
/// the 64x64 tile's bits wherever the device's split-K plan does not split: both accumulate K in
/// one sequential run. A split-K cell sums its K slices apart, so it is held to the reference
/// instead on its first [`SCORED_COLUMNS`] columns, and to the 64x64 tile loosely on all of
/// them. Prints which cells split.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn q2_warp_tiles_match_the_plain_tile_at_prefill_shapes() {
    let mut failures = Vec::new();
    let (mut identical, mut scored) = (0, 0);
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        let fmt = format_name(dtype);
        for (k, n) in [
            (4096usize, 24576usize),
            (12288, 4096),
            (4096, 6144),
            (4096, 4096),
        ] {
            let (w, bytes) = q2_weight(dtype, n, k);
            // Whole chunks of 64 rows, a ragged last chunk, and a ragged one few enough for
            // split-K.
            for m in [512usize, 530, 100] {
                let x = activations(m, k);
                let Some(plain) = q2_run(dtype, (m, k, n), &x, &bytes, PLAIN) else {
                    return;
                };
                let warp = q2_run(dtype, (m, k, n), &x, &bytes, SK).expect("same device");
                let label = format!("{dtype:?} m={m} k={k} n={n}");
                if let Err(why) = check_dispatch(&plain.tags, &format!("native_gemm_{fmt}")) {
                    failures.push(format!("{label} plain: {why}"));
                    continue;
                }
                let split = warp.splits > 1;
                let expect = format!(
                    "native_gemm_warp_{fmt}{}",
                    if split { "_sk_ag" } else { "_n128_ag" }
                );
                say!("q2_warp {label:<34} splits {} {expect}", warp.splits);
                if let Err(why) = check_dispatch(&warp.tags, &expect) {
                    failures.push(format!("{label} {expect}: {why}"));
                    continue;
                }
                if !split {
                    let differ = differing(&plain.got, &warp.got);
                    identical += 1;
                    if differ != 0 || plain.got.len() != warp.got.len() {
                        failures.push(format!(
                            "{label}: {differ} of {} outputs differ from the plain tile",
                            plain.got.len()
                        ));
                    }
                    continue;
                }
                let cols = SCORED_COLUMNS.min(n);
                let got: Vec<f32> = warp
                    .got
                    .chunks(n)
                    .flat_map(|row| row[..cols].iter().copied())
                    .collect();
                let shape = (m, k, cols);
                let (score, order) = q2_score(
                    &warp,
                    &got,
                    &expect,
                    &x,
                    &w[..cols * k],
                    shape,
                    warp.splits,
                    None,
                )
                .expect("dispatch checked above");
                scored += 1;
                say!("    {score}; floor order {order:?}");
                if let Err(why) = score.verdict() {
                    failures.push(format!("{label} {expect}: {why}"));
                }
                let worst = worst_column(&warp.got, &plain.got, n);
                say!("    worst column {worst:.2e} off the plain tile");
                if warp.got.len() != plain.got.len() || worst.is_nan() || worst > LOOSE_COLUMN_BOUND
                {
                    failures.push(format!(
                        "{label} {expect}: a column is {worst:.2e} off the plain tile"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    // A device whose split-K plan never splits scores nothing, which is no gap: every cell was
    // then compared bit for bit. One that splits every cell compares nothing, and fails.
    say!("q2_warp: {identical} cells compared bit for bit, {scored} against the reference");
    assert!(identical > 0, "no cell was compared bit for bit");
}

/// The whole-output comparison of the split-K cells sees what their scored columns cannot: a
/// fault in a column tile past [`SCORED_COLUMNS`] leaves those columns' bits alone and puts a
/// column over [`LOOSE_COLUMN_BOUND`], which the unfaulted run is within. The fault is the last
/// 128-column tile reading each weight row one row on, planted in the weight bytes.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_fault_in_a_later_q2_warp_column_tile_exceeds_the_loose_bound() {
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        let fmt = format_name(dtype);
        let (m, k, n) = (64usize, 4096usize, 512usize);
        let x = activations(m, k);
        let (_, bytes) = q2_weight(dtype, n, k);
        let Some(plain) = q2_run(dtype, (m, k, n), &x, &bytes, PLAIN) else {
            return;
        };
        let row = bytes.len() / n;
        let mut shifted = bytes.clone();
        shifted[(n - 128) * row..].rotate_left(row);
        let clean = q2_run(dtype, (m, k, n), &x, &bytes, SK).expect("same device");
        let bad = q2_run(dtype, (m, k, n), &x, &shifted, SK).expect("same device");
        let suffix = if clean.splits > 1 {
            "_sk_ag"
        } else {
            "_n128_ag"
        };
        let expect = format!("native_gemm_warp_{fmt}{suffix}");
        check_dispatch(&bad.tags, &expect).expect("dispatch");

        let scored = |got: &[f32]| -> Vec<f32> {
            got.chunks(n)
                .flat_map(|row| row[..SCORED_COLUMNS].iter().copied())
                .collect()
        };
        assert_eq!(
            differing(&scored(&clean.got), &scored(&bad.got)),
            0,
            "{fmt}"
        );
        let within = worst_column(&clean.got, &plain.got, n);
        let over = worst_column(&bad.got, &plain.got, n);
        say!(
            "planted later-tile fault ({fmt}, splits {}): worst column {over:.2e}, \
             {within:.2e} without it",
            clean.splits
        );
        assert!(
            within <= LOOSE_COLUMN_BOUND,
            "{fmt}: {within:.2e} unfaulted"
        );
        assert!(over > LOOSE_COLUMN_BOUND, "{fmt}: {over:.2e} not caught");
    }
}

/// A warp tile that reads the next 128-column tile's weights, or skips one 64-element k block,
/// is over its bound and differs from the 64x64 tile. Neither needs a broken shader: the first
/// returns what the unmodified kernel returns on a weight with its column tiles rotated, the
/// second what it returns on activations whose columns of that block are zero. Each output
/// passes against the operands it actually ran on.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_planted_q2_warp_tile_offset_or_dropped_k_block_exceeds_the_bound() {
    for dtype in [DType::Q2_0, DType::Pq2_0] {
        let fmt = format_name(dtype);
        let (m, k, n) = (64usize, 4096usize, 256usize);
        let expect = format!("native_gemm_warp_{fmt}_n128_ag");
        let x = activations(m, k);
        let (w, bytes) = q2_weight(dtype, n, k);
        let Some(plain) = q2_run(dtype, (m, k, n), &x, &bytes, PLAIN) else {
            return;
        };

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
            let r = q2_run(dtype, (m, k, n), ran_x, ran_bytes, N128).expect("same device");
            let score = |x: &[f32], w: &[f32]| {
                q2_score(&r, &r.got, &expect, x, w, (m, k, n), 1, None)
                    .expect("dispatch")
                    .0
            };
            let err = score(&x, &w)
                .verdict()
                .expect_err("the fault must exceed the bound");
            say!("planted {fault} ({fmt}), caught: {err}");
            assert!(
                err.contains("its bound"),
                "caught by the bound itself: {err}"
            );
            assert!(differing(&plain.got, &r.got) > 0, "{fault} ({fmt})");
            score(ran_x, ran_w)
                .verdict()
                .expect("the same output is right for the operands it ran on");
        }
    }
}
