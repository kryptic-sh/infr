//! The flash prefill attention: GPU parity, and the choice of its builds.

use super::*;

/// A split override of zero falls back to the adaptive policy, like an out-of-range one,
/// instead of reaching the `ksplit` division.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_zero_split_override_falls_back() {
    let zero = be_with(|v| {
        v.tune.pin("attn_pv.splits", "0");
        v.tune.pin("attn_flash.splits", "0");
    });
    if !crate::test_has_f16_coopmat(&zero, "attention_zero_split_override_falls_back") {
        return;
    }
    run_attn_prefill_nonfa(&zero, 70, 300, 4, 2, 128, 0, 0.0, false);
    run_attn_prefill_flash(&zero, 128, 500, 2, 1, 128);
    run_attn_flash_reg(&zero, 200, 600, 2, 1, 128);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_matches_cpu() {
    let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_matches_cpu") {
        return;
    }
    for &(q, kv, nh, nkv, hd) in &[
        (64usize, 64usize, 2usize, 1usize, 128usize),
        (128, 200, 4, 2, 128),
        (70, 70, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (80, 300, 9, 3, 64),
        (448, 2000, 16, 8, 128), // qwen3-shaped, multi-block kv
    ] {
        run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
    }
    // force the split-K flash path (partial+combine) and verify the merge is correct
    let split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "4");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
    // Force the bm=32 tile (otherwise selected on sub-64 KB-shared devices like NVIDIA /
    // MoltenVK, for partial tiles, and where a tuning row sets `attn_flash.force_bm32`) so the
    // small shaders get numeric-parity coverage on any GPU: the fused kernel
    // (hd=64), the warp split-K partial+combine (hd=128), and the non-warp partial
    // (`flash_warp = false`). Without this, a 64 KB device that no such row matches exercises
    // only the bm=64 build.
    let bm32 = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash(&bm32, 80, 300, 9, 3, 64); // fused attn_flash_bm32
    run_attn_prefill_flash(&bm32, 128, 200, 4, 2, 128); // warp partial+combine (bm32)
    run_attn_prefill_flash(&bm32, 448, 2000, 16, 8, 128); // warp, multi-block kv
    let bm32_nowarp = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash(&bm32_nowarp, 128, 500, 2, 1, 128); // non-warp attn_flash_partial_bm32

    // `attn_flash.sg_rows`: attn_flash_sg at one split and at several (the cases above pin it
    // off, so a row that turns it on leaves them on the warp/own builds).
    let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
    run_attn_prefill_flash(&sg, 70, 70, 2, 2, 128);
    run_attn_prefill_flash(&sg, 448, 2000, 16, 8, 128);
    let sg_split = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash(&sg_split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&sg_split, 128, 500, 2, 1, 128);
    assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
    assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
}

/// `attn_flash_own_bm16_hd256`: the hd=256 BM=16 accumulator-O flash prefill against the CPU
/// reference, causal GQA shapes over multi-block kv, a partial query tile, keys past the last
/// full 64-key block, and small-m shapes that take split-K (n_splits > 1) and its hd=256
/// `attn_flash_combine` pass. Each case asserts the dispatched pipeline, its grid and whether the
/// combine ran.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attention_prefill_flash_hd256_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_hd256_matches_cpu";
    let be = be_with(|v| v.tune.pin("attn_flash.fresh_acc", "false"));
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    if be.max_shared_memory_bytes() < crate::recorder::flash_hd256_tile_shared_bytes() {
        infr_testkit::note_skip(&format_args!(
            "{NAME} needs {} B of shared memory, the device has {}",
            crate::recorder::flash_hd256_tile_shared_bytes(),
            be.max_shared_memory_bytes()
        ));
        return;
    }
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 128usize, 4usize, 2usize),
        (128, 300, 2, 1),
        (70, 500, 4, 2),
        (192, 500, 2, 1),
        (448, 2000, 16, 8),
        (64, 2000, 16, 4),
    ] {
        run_attn_prefill_flash_hd256(&be, q_len, kv_len, nh, nkv);
    }
    // Pinned split-K forces n_splits > 1, exercising the combine at hd=256.
    let split = be_with(|v| {
        v.tune.pin("attn_flash.fresh_acc", "false");
        v.tune.pin("attn_flash.splits", "4");
    });
    for &(q_len, kv_len, nh, nkv) in &[(128usize, 2000usize, 16usize, 8usize), (64, 1000, 4, 2)] {
        run_attn_prefill_flash_hd256(&split, q_len, kv_len, nh, nkv);
    }
}

/// One `attention_prefill_flash` at hd=256, checking the dispatched pipeline, grid and combine
/// dispatch, then comparing the output with the CPU reference.
fn run_attn_prefill_flash_hd256(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
) {
    let hd = 256usize;
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(q_len * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 64) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 64) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let ((), grids) = crate::recorder::capture_test_grids(|| {
        let rec = be.recorder().unwrap();
        rec.attention_prefill_flash(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Off,
            None,
            0.0,
        );
        rec.finish().unwrap();
    });
    let kernel = flash_kernel_name(be.tuning(), "attn_flash_own_bm16_hd256");
    let tile_wg = ((mpad / 16) * nh) as u32;
    let n_splits = be.tuning().flash.count(tile_wg, kv_len as u32);
    let partials: Vec<_> = grids
        .iter()
        .filter(|(name, _)| *name != "attn_flash_combine")
        .collect();
    let [&(got_kernel, grid)] = partials[..] else {
        panic!("hd256 flash expected one partial dispatch, got {grids:?}");
    };
    assert_eq!(
        got_kernel, kernel,
        "hd256 flash dispatched {got_kernel}, expected {kernel}"
    );
    assert_eq!(
        grid,
        [tile_wg, n_splits, 1],
        "hd256 flash grid q={q_len} kv={kv_len} nh={nh} nkv={nkv}"
    );
    assert_eq!(
        grids.iter().any(|(name, _)| *name == "attn_flash_combine"),
        n_splits > 1,
        "hd256 flash combine dispatch at n_splits={n_splits}: {grids:?}"
    );
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!(
        "hd256 flash q={q_len} kv={kv_len} nh={nh} nkv={nkv} splits={n_splits} max_err={err:e}"
    );
    assert!(
        err < 5e-3,
        "hd256 flash mismatch at q={q_len} kv={kv_len}: {err}"
    );
}

/// `attn_flash_sg_hd64` and `attn_flash_sg_hd64_fa`: the hd=64 subgroup-row flash prefill against
/// the CPU reference at `n_splits == 1` and split-K (`n_splits == 4`), with and without per-head
/// sinks, and with `attn_flash.fresh_acc` off and on. Each case asserts the dispatched partial and
/// combine kernels and checks max absolute error against the f64 CPU reference.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attention_prefill_flash_sg_hd64_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_sg_hd64_matches_cpu";
    let probe = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
    if !crate::test_has_f16_coopmat(&probe, NAME) {
        return;
    }
    if probe.max_shared_memory_bytes() < crate::recorder::FLASH_SG_SHARED_BYTES {
        infr_testkit::note_skip(&format_args!(
            "{NAME} needs {} B of shared memory, the device has {}",
            crate::recorder::FLASH_SG_SHARED_BYTES,
            probe.max_shared_memory_bytes()
        ));
        return;
    }
    let hd = 64usize;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let cpu_ref = |q: &[f32],
                   k: &[f32],
                   v: &[f32],
                   sinks: Option<&[f32]>,
                   q_len: usize,
                   kv_len: usize,
                   nh: usize,
                   nkv: usize,
                   pos_offset: usize|
     -> Vec<f32> {
        let scale = 1.0f64 / (hd as f64).sqrt();
        let g = nh / nkv;
        let mut out = vec![0.0f32; q_len * nh * hd];
        for r in 0..q_len {
            let qpos = pos_offset + r;
            let k_end = kv_len.min(qpos + 1);
            for h in 0..nh {
                let kvh = h / g;
                let mut scores = Vec::with_capacity(k_end);
                let mut m = f64::NEG_INFINITY;
                for j in 0..k_end {
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += f64::from(q[(r * nh + h) * hd + d])
                            * f64::from(k[(j * nkv + kvh) * hd + d]);
                    }
                    let s = dot * scale;
                    if s > m {
                        m = s;
                    }
                    scores.push(s);
                }
                if let Some(sk) = sinks {
                    m = m.max(f64::from(sk[h]));
                }
                let mut sum = 0.0f64;
                let mut acc = vec![0.0f64; hd];
                for (j, &s) in scores.iter().enumerate() {
                    let p = (s - m).exp();
                    sum += p;
                    for d in 0..hd {
                        acc[d] += p * f64::from(v[(j * nkv + kvh) * hd + d]);
                    }
                }
                if let Some(sk) = sinks {
                    sum += (f64::from(sk[h]) - m).exp();
                }
                for d in 0..hd {
                    out[(r * nh + h) * hd + d] = if sum > 0.0 {
                        (acc[d] / sum) as f32
                    } else {
                        0.0
                    };
                }
            }
        }
        out
    };

    for fresh_acc in [false, true] {
        let want_kernel = if fresh_acc {
            "attn_flash_sg_hd64_fa"
        } else {
            "attn_flash_sg_hd64"
        };
        for splits in [1u32, 4u32] {
            let be = be_with(|v| {
                v.tune.pin("attn_flash.sg_rows", "true");
                v.tune.pin("attn_flash.splits", &splits.to_string());
                v.tune.pin(
                    "attn_flash.fresh_acc",
                    if fresh_acc { "true" } else { "false" },
                );
            });
            for &(q_len, kv_len, nh, nkv) in
                &[(70usize, 300usize, 8usize, 2usize), (128, 500, 16, 4)]
            {
                let pos_offset = kv_len - q_len;
                let mpad = q_len.div_ceil(64) * 64;
                let q = r16(&synth(q_len * nh * hd, 11));
                let k = r16(&synth(kv_len * nkv * hd, 17));
                let v = r16(&synth(kv_len * nkv * hd, 23));
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let mut kp = k.clone();
                kp.resize((kv_len + 64) * nkv * hd, 0.0);
                let mut vp = v.clone();
                vp.resize((kv_len + 64) * nkv * hd, 0.0);
                let bq = upf16(&be, &qp);
                let bk = upf16(&be, &kp);
                let bv = upf16(&be, &vp);
                let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                let po = be
                    .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
                    .unwrap();
                let pmb = be
                    .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let plb = be
                    .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let sinks_vals: Vec<f32> = (0..nh)
                    .map(|h| ((h % 5) as f32 - 2.0) * 1.5 + 0.25)
                    .collect();
                let bsk = be.alloc(nh * 4, BufferUsage::Weights).unwrap();
                be.upload(bsk.as_ref(), bytemuck::cast_slice(&sinks_vals))
                    .unwrap();

                for with_sinks in [false, true] {
                    let sk_opt = with_sinks.then_some(bsk.as_ref());
                    let ((), grids) = crate::recorder::capture_test_grids(|| {
                        let rec = be.recorder().unwrap();
                        rec.attention_prefill_flash_impl(
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            bo.as_ref(),
                            po.as_ref(),
                            pmb.as_ref(),
                            plb.as_ref(),
                            q_len,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos_offset,
                            FlashStage::Off,
                            None,
                            0.0,
                            sk_opt,
                            kv_len * nkv * hd,
                        );
                        rec.finish().unwrap();
                    });
                    let tile_wg = ((mpad / 64) * nh) as u32;
                    let partials: Vec<_> = grids
                        .iter()
                        .filter(|(name, _)| !name.starts_with("attn_flash_combine"))
                        .collect();
                    let [&(got_kernel, grid)] = partials[..] else {
                        panic!("hd64 sg flash expected one partial dispatch, got {grids:?}");
                    };
                    assert_eq!(
                        got_kernel, want_kernel,
                        "hd64 sg flash dispatched {got_kernel}, expected {want_kernel}"
                    );
                    assert_eq!(
                        grid,
                        [tile_wg, splits, 1],
                        "hd64 sg flash grid q={q_len} kv={kv_len} nh={nh} nkv={nkv} splits={splits}"
                    );
                    let want_combine = if with_sinks {
                        Some("attn_flash_combine_sinks")
                    } else if splits > 1 {
                        Some("attn_flash_combine")
                    } else {
                        None
                    };
                    let got_combine = grids
                        .iter()
                        .find(|(name, _)| name.starts_with("attn_flash_combine"))
                        .map(|(name, _)| *name);
                    assert_eq!(
                        got_combine, want_combine,
                        "hd64 sg flash combine mismatch (splits={splits}, sinks={with_sinks}): {grids:?}"
                    );

                    let mut bytes = vec![0u8; mpad * nh * hd * 4];
                    be.download(bo.as_ref(), &mut bytes).unwrap();
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let want = cpu_ref(
                        &q,
                        &k,
                        &v,
                        with_sinks.then_some(sinks_vals.as_slice()),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        pos_offset,
                    );
                    let err = got[..q_len * nh * hd]
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, infr_testkit::nan_max);
                    assert!(
                        err < 5e-3,
                        "{want_kernel} mismatch at q={q_len} kv={kv_len} splits={splits} sinks={with_sinks}: {err}"
                    );
                }
            }
        }
    }
}

/// `attn_flash.coopmat2`: the `VK_NV_cooperative_matrix2` flash partial against the CPU
/// reference (`run_attn_prefill_flash`'s bound, max abs error < 5e-3 on f16 Q/K/V), at one split
/// and at several, over GQA, a partial query tile, multi-block kv and kv past the last full
/// block. Skips without `caps.coopmat2` (no device on the dev box has it): the test an NVIDIA
/// Ada / Blackwell run validates the build with.
#[test]
#[ignore = "requires a Vulkan GPU with VK_NV_cooperative_matrix2"]
fn attention_prefill_flash_coopmat2_matches_cpu() {
    let be = be_with(|v| v.tune.pin("attn_flash.coopmat2", "true"));
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_coopmat2_matches_cpu") {
        return;
    }
    if !be.caps().coopmat2 {
        infr_testkit::note_skip(
            &"attention_prefill_flash_coopmat2_matches_cpu needs VK_NV_cooperative_matrix2",
        );
        return;
    }
    // Plain, over GQA, a partial query tile, multi-block kv, kv past the last full block and
    // a small-m deep-kv shape; planted (the two high keys that exercise the correction paths,
    // and with two KV heads or more the +inf key, see `run_attn_prefill_flash_with`) where
    // the prefix before the query rows is long enough for the planted keys to land in an
    // earlier block than the last (kv - q >= 128, as in
    // `attention_prefill_flash_rescale_skip_matches_cpu`).
    for &(q, kv, nh, nkv, hd) in &[
        (64usize, 64usize, 2usize, 1usize, 128usize),
        (128, 200, 4, 2, 128),
        (70, 70, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (448, 2000, 16, 8, 128),
        (16, 2048, 8, 2, 128),
    ] {
        run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
        if kv - q >= 128 {
            run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
        }
    }
    let split = be_with(|v| {
        v.tune.pin("attn_flash.coopmat2", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
    run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
    run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
    // Precedence: with the GQA fold, `sg_rows` and `row_own` all on, a small-m GQA deep shape
    // the fold would take (8 rows x a group of 4 = 32 folded rows, past `min_kv_deep`) still
    // takes the coopmat2 build.
    let all = be_with(|v| {
        v.tune.pin("attn_flash.coopmat2", "true");
        v.tune.pin("attn_flash.gqa_fold", "true");
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.row_own", "true");
    });
    let (rows, kv, nh, nkv) = (8usize, 8192usize, 32usize, 8usize);
    // The same tuning without coopmat2 folds this call, so the case shows coopmat2 overriding
    // the fold rather than a shape the fold would have passed on anyway.
    let mut no_cm2 = all.tuning().clone();
    no_cm2.flash_coopmat2 = false;
    assert!(
        flash_fold_plan(
            &no_cm2,
            all.max_shared_memory_bytes(),
            all.caps().compute_units,
            rows,
            nh,
            nkv,
            kv,
        )
        .is_some(),
        "the precedence shape is not one the GQA fold takes"
    );
    run_attn_prefill_flash(&all, rows, kv, nh, nkv, 128);
    assert_eq!(flash_builds(&be), ["attn_flash_cm2"]);
    assert_eq!(flash_builds(&split), ["attn_flash_cm2"]);
    assert_eq!(flash_builds(&all), ["attn_flash_cm2"]);
}

fn run_attn_prefill_flash(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) {
    run_attn_prefill_flash_with(be, q_len, kv_len, nh, nkv, hd, false);
}

/// The flash prefill kernels skip their O rescale for a key block in which every row's
/// correction is exactly 1.0 (no row's max moved), and take it otherwise. Planted (`run_attn_prefill_flash_with`): two keys scoring far above every
/// other key, the second a little higher, so the block holding it rescales by a correction
/// between 0.5 and 1.0 and the later blocks of every row that sees it skip; and, with two
/// KV heads or more, a `+inf` key in KV head 0 early in the prefix, so
/// that head's rows take a NaN correction in every later block: that runs the NaN path, but
/// those rows are NaN whether it skips or rescales, so only their confinement to KV head 0's
/// query heads is checked. Every row whose reference
/// is finite is held to the CPU reference, over the builds and splits of
/// `attention_prefill_flash_matches_cpu`, `attn_flash_sg` among them.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_rescale_skip_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_rescale_skip_matches_cpu";
    let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    let shapes: &[(usize, usize, usize, usize, usize)] = &[
        (128, 200, 4, 2, 128),
        (70, 700, 2, 2, 128),
        (192, 500, 2, 1, 128),
        (80, 300, 9, 3, 64),
        (448, 2000, 16, 8, 128),
    ];
    for &(q, kv, nh, nkv, hd) in shapes {
        run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
    }
    let split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "4");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
    run_attn_prefill_flash_with(&split, 128, 500, 2, 1, 128, true);
    let bm32 = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    run_attn_prefill_flash_with(&bm32, 80, 300, 9, 3, 64, true);
    run_attn_prefill_flash_with(&bm32, 448, 2000, 16, 8, 128, true);
    let bm32_nowarp = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash_with(&bm32_nowarp, 128, 500, 2, 1, 128, true);
    let nowarp_split = be_with(|v| {
        v.tune.pin("attn_flash.splits", "3");
        v.tune.pin("attn_flash.warp", "false");
    });
    run_attn_prefill_flash_with(&nowarp_split, 70, 700, 2, 2, 128, true);
    let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
    for &(q, kv, nh, nkv, hd) in shapes.iter().filter(|s| s.4 == 128) {
        run_attn_prefill_flash_with(&sg, q, kv, nh, nkv, hd, true);
    }
    let sg_split = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.splits", "4");
    });
    run_attn_prefill_flash_with(&sg_split, 64, 2000, 16, 8, 128, true);
    run_attn_prefill_flash_with(&sg_split, 128, 500, 2, 1, 128, true);
    assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
    assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
}

/// [`run_attn_prefill_flash`], with the rescale plants of
/// `attention_prefill_flash_rescale_skip_matches_cpu` when `plant` is set.
fn run_attn_prefill_flash_with(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    plant: bool,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let mut q = r16(&synth(q_len * nh * hd, 1));
    let mut k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    // The planted keys score through dimension 0 alone, where every query is 1.0.
    // Two keys far above the rest, `mid` then `big` a few tenths higher, early enough that
    // every row sees both and blocks follow `big` in every row's range.
    let (mid, big) = (pos_offset / 4, pos_offset * 3 / 4);
    let (k_mid, k_big) = (68.0f32, 72.0f32);
    let inf = (nkv >= 2 && pos_offset >= 128).then_some(pos_offset / 2);
    if plant {
        for x in q.chunks_mut(hd) {
            x[0] = 1.0;
        }
        for (j, x) in [(mid, k_mid), (big, k_big)] {
            for kvh in 0..nkv {
                let b = (j * nkv + kvh) * hd;
                k[b..b + hd].fill(0.0);
                k[b] = x;
            }
        }
        if let Some(j) = inf {
            let b = j * nkv * hd;
            k[b..b + hd].fill(0.0);
            k[b] = f32::INFINITY;
        }
    }
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 64) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 64) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        FlashStage::Off,
        None,
        0.0,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    if plant {
        let label = format!("attn_prefill_flash planted q_len={q_len} kv_len={kv_len}");
        // `mid` and `big` outscore every other finite key by a wide margin. So where they
        // fall in different blocks, `big`'s block takes a correction of exp(mid - big),
        // between 0.5 and 1.0 and weighing on `mid`'s large share of O, which a skip there
        // would leave unscaled; and no later block moves the max of a row that sees `big`,
        // so its correction there is exactly exp(0) = 1.0 and the block skips.
        let scale = 1.0 / (hd as f32).sqrt();
        let mut other = f32::NEG_INFINITY;
        for (qi, x) in q.chunks(hd).enumerate() {
            let kvh = (qi % nh) / (nh / nkv);
            for j in (0..kv_len).filter(|&j| j != mid && j != big && Some(j) != inf) {
                let b = (j * nkv + kvh) * hd;
                let d: f32 = x.iter().zip(&k[b..b + hd]).map(|(a, c)| a * c).sum();
                other = other.max(d * scale);
            }
        }
        let corr = ((k_mid - k_big) * scale).exp();
        assert!(
            k_mid * scale - other > 1.0 && (0.5..1.0).contains(&corr),
            "{label}: the planted keys score {} and {} against {other}",
            k_mid * scale,
            k_big * scale
        );
        let (compared, poisoned) =
            finite_rows_match(&label, &got[..q_len * nh * hd], &want, hd, nh, 5e-3, |_| {
                false
            });
        assert!(compared > 0, "{label}: no row was compared");
        assert!(
            big / 64 < (pos_offset + q_len - 1) / 64,
            "{label}: no key block follows the big key's, so none would skip"
        );
        // The +inf key makes every row of KV head 0's query heads NaN, on the host too.
        assert_eq!(
            poisoned,
            if inf.is_some() { q_len * (nh / nkv) } else { 0 },
            "{label}: the +inf key poisoned an unexpected number of rows"
        );
        println!(
            "{label}: compared {compared} slices, {poisoned} poisoned (keys {mid} and \
             {big}, +inf key {inf:?})"
        );
        return;
    }
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_prefill_flash q_len={q_len} kv_len={kv_len} max_err={err:e}");
    assert!(err < 5e-3, "attn_prefill_flash mismatch: {err}");
}

/// The GQA-folded flash prefill (`attn_flash.gqa_fold`), at the deep short-suffix
/// shapes the tier could not reach before. A tile row is a (token, query head) pair, so a
/// 2/4/8/16-row suffix fills a 16/32/64-row tile. Each shape is held to the CPU reference,
/// and the dispatch is checked to be the folded build at the plan's tile, grid and split
/// count. The folded output is also compared with the unfolded accumulator-O build's on the
/// same input, reporting the worst |Δ| and the KL between the two per-head output
/// distributions. That comparison is not a proof the fold ran: where the two split policies
/// happen to agree on a count, the two builds compute every row identically, and the test
/// asserts the outputs are then bit-identical.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_gqa_fold_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_gqa_fold_matches_cpu";
    // Leave `attn_flash.sg_rows` at the device default (true on RX 7900 XTX AMD Windows and
    // RX 9060 XT RADV): `gqa_fold` must take precedence over `sg_rows` on small-m GQA calls.
    let be = be_with(|v| {
        v.tune.pin("attn_flash.gqa_fold", "true");
    });
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    // The unfolded arm runs the same kernel without the fold. The row mapping alone moves no
    // bits, so the two outputs differ only where their split boundaries do.
    let plain_be = be_with(|v| {
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.row_own", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
    });
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let hd = 128usize;
    // (rows, keys, nh, nkv, non-finite Q padding & K/V past kv_len): deep suffixes whose folded
    // rows fill a tile, including multi-tile partial-last-tile shapes (`tile > 0` with `qr0 + qtok
    // > q_len`) and non-tile-aligned `q_len = 5`. The `stale` cases leave NaN/∞ in Q padding rows
    // (`q_len..mpad`) and K/V rows past `kv_len`, which valid rows must not take in.
    let cases: &[(usize, usize, usize, usize, bool)] = &[
        (2, 8704, 32, 8, false),
        (4, 8704, 32, 8, false),
        (5, 8704, 16, 8, true),
        (5, 8704, 32, 8, true),
        (6, 8704, 32, 8, false),
        (8, 8704, 32, 4, false),
        (10, 8704, 32, 4, false),
        (8, 9000, 32, 4, false),
        (16, 8704, 16, 8, false),
        (8, 8704, 32, 4, true),
    ];
    for &(q_len, kv_len, nh, nkv, stale) in cases {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let q = r16(&synth(q_len * nh * hd, 1));
        let k = r16(&synth(kv_len * nkv * hd, 2));
        let v = r16(&synth(kv_len * nkv * hd, 3));
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        let padrows = kv_len + 128;
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize(padrows * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize(padrows * nkv * hd, 0.0);
        if stale {
            for j in q_len..mpad {
                let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                let b = j * nh * hd;
                qp[b..b + nh * hd].fill(x);
            }
            for j in kv_len..padrows {
                let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                let b = j * nkv * hd;
                kp[b..b + nkv * hd].fill(x);
                vp[b..b + nkv * hd].fill(x);
            }
        }
        let run = |be: &VulkanBackend, splits: usize| -> Vec<f32> {
            let bq = upf16(be, &qp);
            let bk = upf16(be, &kp);
            let bv = upf16(be, &vp);
            let bytes = run_flash_bytes_with_splits(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
                splits,
            );
            bytemuck::cast_slice(&bytes).to_vec()
        };
        let (fold_bm, fold_splits) = flash_fold_plan(
            be.tuning(),
            be.max_shared_memory_bytes(),
            be.caps().compute_units,
            q_len,
            nh,
            nkv,
            kv_len,
        )
        .unwrap_or_else(|| {
            panic!("{NAME}: q={q_len} kv={kv_len} nh={nh} nkv={nkv} takes no fold plan")
        });
        let label = format!("{NAME} q={q_len} kv={kv_len} nh={nh} nkv={nkv} bm={fold_bm}");
        // The fold must actually have run: the partial dispatched is the folded build at
        // the plan's tile, over one workgroup a (query tile, KV head) and the plan's splits.
        // The outputs alone cannot show it: where the unfolded build happens to resolve the
        // same split boundaries, the two compute every row in the same order.
        let (got, grids) = crate::recorder::capture_test_grids(|| run(&be, fold_splits as usize));
        let (fold_name, _) = crate::kernels::attn_flash_own_fold_spv(fold_bm);
        let fold_wg = (q_len as u32).div_ceil(fold_bm / (nh / nkv) as u32) * nkv as u32;
        let partials: Vec<_> = grids
            .iter()
            .filter(|(k, _)| *k != "attn_flash_combine")
            .collect();
        assert_eq!(
            partials,
            [&(fold_name, [fold_wg, fold_splits, 1])],
            "{label}: the folded partial did not run"
        );
        let folded = &got[..q_len * nh * hd];
        let (compared, _) = finite_rows_match(&label, folded, &want, hd, nh, 5e-3, |_| false);
        assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
        // The scratch is sized for the unfolded ceiling; the split count is what the plain
        // policy resolves, read off the dispatched grid.
        let (plain, plain_grids) = crate::recorder::capture_test_grids(|| {
            run(&plain_be, crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize)
        });
        let plain_parts: Vec<_> = plain_grids
            .iter()
            .filter(|(k, _)| *k != "attn_flash_combine")
            .collect();
        let [&(plain_name, [_, plain_splits, _])] = plain_parts[..] else {
            panic!("{label}: the unfolded arm ran {plain_parts:?}");
        };
        assert!(
            plain_name.starts_with("attn_flash_own") && !plain_name.contains("fold"),
            "{label}: the unfolded arm ran {plain_name}"
        );
        let plain = &plain[..q_len * nh * hd];
        let max_delta = folded
            .iter()
            .zip(plain)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        if plain_splits == fold_splits {
            assert_eq!(
                max_delta, 0.0,
                "{label}: both arms ran {fold_splits} splits, so the outputs must match bit \
                 for bit"
            );
        }
        // KL between the per-(row, head) softmaxes of the two output vectors, as a second
        // view of how far the fold's bits moved (the kernel's own accuracy check above is
        // against the CPU).
        let mut max_kl = 0.0f64;
        for (a, b) in folded.chunks(hd).zip(plain.chunks(hd)) {
            let (pa, pb) = (softmax64(a), softmax64(b));
            let kl: f64 = pa.iter().zip(&pb).map(|(p, q)| p * (p / q).ln()).sum();
            max_kl = infr_testkit::nan_max64(max_kl, kl);
        }
        println!(
            "{label}: splits={fold_splits} unfolded splits={plain_splits} max_err={:e} \
             max|Δ| unfolded={max_delta:e} max KL={max_kl:e}",
            folded
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max)
        );
    }
}

/// The `hd == 64` GQA-folded flash builds (`attn_flash_own_fold*_hd64`, `BM = 16, 32, 64`)
/// dispatch on `rows = 2, 4, 8` with `nh = 64, nkv = 8` (`g = 8`) and match the CPU reference.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn attention_prefill_flash_gqa_fold_hd64_matches_cpu() {
    const NAME: &str = "attention_prefill_flash_gqa_fold_hd64_matches_cpu";
    let be = be_with(|v| {
        v.tune.pin("attn_flash.gqa_fold", "true");
    });
    if !crate::test_has_f16_coopmat(&be, NAME) {
        return;
    }
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let (hd, nh, nkv, kv_len) = (64usize, 64usize, 8usize, 8704usize);
    for (q_len, want_bm) in [(2usize, 16u32), (4, 32), (8, 64)] {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let q = r16(&synth(q_len * nh * hd, 11 + q_len));
        let k = r16(&synth(kv_len * nkv * hd, 37 + q_len));
        let v = r16(&synth(kv_len * nkv * hd, 71 + q_len));
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        let padrows = kv_len + 128;
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize(padrows * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize(padrows * nkv * hd, 0.0);
        let (fold_bm, fold_splits) = flash_fold_plan(
            be.tuning(),
            be.max_shared_memory_bytes(),
            be.caps().compute_units,
            q_len,
            nh,
            nkv,
            kv_len,
        )
        .unwrap_or_else(|| {
            panic!("{NAME}: q={q_len} kv={kv_len} nh={nh} nkv={nkv} hd={hd} takes no fold plan")
        });
        assert_eq!(fold_bm, want_bm, "{NAME}: q={q_len} expected BM={want_bm}");
        let label = format!("{NAME} q={q_len} kv={kv_len} nh={nh} nkv={nkv} hd={hd} bm={fold_bm}");
        let bq = upf16(&be, &qp);
        let bk = upf16(&be, &kp);
        let bv = upf16(&be, &vp);
        let (bytes, grids) = crate::recorder::capture_test_grids(|| {
            run_flash_bytes_with_splits(
                &be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
                fold_splits as usize,
            )
        });
        let (fold_name, _) = crate::kernels::attn_flash_own_fold_hd64_spv(fold_bm);
        let fold_wg = (q_len as u32).div_ceil(fold_bm / (nh / nkv) as u32) * nkv as u32;
        let partials: Vec<_> = grids
            .iter()
            .filter(|(k, _)| *k != "attn_flash_combine")
            .collect();
        assert_eq!(
            partials,
            [&(fold_name, [fold_wg, fold_splits, 1])],
            "{label}: the hd=64 folded partial did not run"
        );
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let folded = &got[..q_len * nh * hd];
        let (compared, _) = finite_rows_match(&label, folded, &want, hd, nh, 5e-3, |_| false);
        assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
    }
}

/// The flash prefill takes any score scale: a YaRN file's `gain/√hd` and gemma4's 1.0 as well
/// as the default, on the routes the shared flash kernels serve here (the fused kernel, the
/// split-K partial and warp builds, the 32-row tile, the accumulator-O and subgroup-row
/// builds, the GQA fold, the staged build and the device-address reads). Each run is held to
/// the CPU reference at its own scale, the default (`0.0`, the kernels' own `1/√hd`)
/// included, and the reference must move with the scale by far more than the tolerance, so a
/// scale the kernel ignored (or a default substituted for it) fails. No comparison against a
/// host-computed `1/√hd` is made, bit for bit or otherwise: Vulkan does not guarantee a
/// correctly rounded `sqrt` or divide, so the identity guarantee is the `0.0` route itself,
/// not an equality that would fail on a driver that rounds differently.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_takes_any_score_scale() {
    const NAME: &str = "attention_prefill_flash_takes_any_score_scale";
    const TOL: f32 = 5e-3;
    let hd = 128usize;
    let default_scale = 1.0 / (hd as f32).sqrt();
    // Bonsai's YaRN gain on the 1/√hd scale (`Config::yarn_score_gain`), and gemma4's 1.0.
    let scales = [1.44 * default_scale, 1.0];
    type Pins = &'static [(&'static str, &'static str)];
    let routes: &[(&str, Pins)] = &[
        ("default", &[]),
        ("row_own", &[("attn_flash.row_own", "true")]),
        ("sg_rows", &[("attn_flash.sg_rows", "true")]),
        ("force_bm32", &[("attn_flash.force_bm32", "true")]),
        ("partial", &[("attn_flash.warp", "false")]),
        (
            "fused",
            &[("attn_flash.warp", "false"), ("attn_flash.splits", "1")],
        ),
        ("kv_bda", &[("attn_flash.kv_bda", "true")]),
    ];
    let synth = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    // (query rows, keys, nh, nkv, GQA fold): a prefill chunk at depth, and a short deep suffix
    // the fold takes.
    let shapes: &[(usize, usize, usize, usize, bool)] =
        &[(192, 2000, 16, 8, false), (16, 8704, 16, 8, true)];
    let mut ran = 0;
    // Asked of the first backend and kept, so the skip line prints once.
    let mut stage_fits = None;
    for &(name, pins) in routes {
        for &(q_len, kv_len, nh, nkv, fold) in shapes {
            let be = be_with(|v| {
                for (k, val) in pins {
                    v.tune.pin(k, val);
                }
                v.tune
                    .pin("attn_flash.gqa_fold", if fold { "true" } else { "false" });
            });
            if !crate::test_has_f16_coopmat(&be, NAME) {
                return;
            }
            let splits = if fold {
                flash_fold_plan(
                    be.tuning(),
                    be.max_shared_memory_bytes(),
                    be.caps().compute_units,
                    q_len,
                    nh,
                    nkv,
                    kv_len,
                )
                .map_or(8, |(_, n)| n as usize)
            } else {
                8
            };
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let padrows = kv_len + 128;
            let q = r16(&synth(q_len * nh * hd, 1));
            let k = r16(&synth(kv_len * nkv * hd, 2));
            let v = r16(&synth(kv_len * nkv * hd, 3));
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            let (bq, bk, bv) = (upf16(&be, &qp), upf16_kv(&be, &kp), upf16_kv(&be, &vp));
            let addr = bk.device_addr().zip(bv.device_addr());
            let stages: &[(FlashStage, Option<(u64, u64)>)] = &[
                (FlashStage::Off, None),
                (FlashStage::Off, addr),
                (FlashStage::Stage, None),
            ];
            let stage_fits = *stage_fits.get_or_insert_with(|| {
                staged_flash_builds_fit(
                    NAME,
                    "attn_flash.stage",
                    be.max_shared_memory_bytes(),
                    "the unstaged cases still run",
                )
            });
            for &(stage, kv_addr) in stages {
                if matches!(stage, FlashStage::Stage) && !stage_fits {
                    continue;
                }
                let run = |scale: f32| -> Vec<f32> {
                    let (bytes, _) = run_flash_parts_scaled(
                        &be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        (q_len, kv_len, nh, nkv, hd, pos_offset),
                        stage,
                        kv_addr,
                        false,
                        splits,
                        scale,
                    );
                    bytemuck::cast_slice::<u8, f32>(&bytes)[..q_len * nh * hd].to_vec()
                };
                let label = format!(
                    "{NAME} route={name} q={q_len} kv={kv_len} stage={stage:?} bda={}",
                    kv_addr.is_some()
                );
                let want_default = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
                let (compared, _) = finite_rows_match(
                    &format!("{label} default scale"),
                    &run(0.0),
                    &want_default,
                    hd,
                    nh,
                    TOL,
                    |_| false,
                );
                assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                for &scale in &scales {
                    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, scale);
                    let moved = want
                        .iter()
                        .zip(&want_default)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, f32::max);
                    assert!(
                        moved > 8.0 * TOL,
                        "{label} scale={scale}: the reference barely moves with the scale \
                         ({moved:e}), so the check could not tell it from the default"
                    );
                    let got = run(scale);
                    let (compared, _) = finite_rows_match(
                        &format!("{label} scale={scale}"),
                        &got,
                        &want,
                        hd,
                        nh,
                        TOL,
                        |_| false,
                    );
                    assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                    ran += 1;
                }
            }
        }
    }
    assert!(ran > 0, "{NAME}: no case ran");
    println!("{NAME}: {ran} scaled runs held to the CPU reference");
}

/// Run one `attention_prefill_flash` and return the raw f32 output bytes (for BITWISE compares).
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_bytes(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
) -> Vec<u8> {
    run_flash_bytes_with_splits(
        be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, stage, kv_addr, 8,
    )
}

/// [`run_flash_bytes`] with the partials scratch sized for `splits` (the GQA fold raises the
/// count past the unfolded ceiling of 8).
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_bytes_with_splits(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    splits: usize,
) -> Vec<u8> {
    let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
    run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, false, splits).0
}

/// The split-K partials of one flash prefill, as the combine reads them: `po`
/// `[split, mpad, nh, hd]`, `pm` and `pl` `[split, mpad, nh]`, for every scratch split.
type FlashPartials = (Vec<f32>, Vec<f32>, Vec<f32>);

/// [`run_flash_bytes`], and with `keep` the partials too. `dims` is
/// `(q_len, kv_len, nh, nkv, hd, pos_offset)`.
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_parts(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
) -> (Vec<u8>, Option<FlashPartials>) {
    run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, keep, 8)
}

#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_parts_with_splits(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
    splits: usize,
) -> (Vec<u8>, Option<FlashPartials>) {
    run_flash_parts_scaled(be, bq, bk, bv, dims, stage, kv_addr, keep, splits, 0.0)
}

/// [`run_flash_parts_with_splits`] at the score scale `scale` (`0.0` = the kernel's `1/√hd`).
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_parts_scaled(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    dims: (usize, usize, usize, usize, usize, usize),
    stage: FlashStage,
    kv_addr: Option<(u64, u64)>,
    keep: bool,
    splits: usize,
    scale: f32,
) -> (Vec<u8>, Option<FlashPartials>) {
    let (q_len, kv_len, nh, nkv, hd, pos_offset) = dims;
    let mpad = q_len.div_ceil(64) * 64;
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let usage = if keep {
        BufferUsage::Readback
    } else {
        BufferUsage::Activations
    };
    let po = be.alloc(splits * mpad * nh * hd * 4, usage).unwrap();
    let pmb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
    let plb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash(
        bq,
        bk,
        bv,
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        stage,
        kv_addr,
        scale,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let parts = keep.then(|| {
        let get = |b: &dyn Buffer, n: usize| -> Vec<f32> {
            let mut raw = vec![0u8; n * 4];
            be.download(b, &mut raw).unwrap();
            bytemuck::cast_slice(&raw).to_vec()
        };
        (
            get(po.as_ref(), splits * mpad * nh * hd),
            get(pmb.as_ref(), splits * mpad * nh),
            get(plb.as_ref(), splits * mpad * nh),
        )
    });
    (bytes, parts)
}

/// The 32-row warp flash tile (`attn_flash_warp_bm32`, and its `_bda` twin) is bit-identical
/// to the 64-row one (`attn_flash_warp`, `attn_flash_warp_bda`) on the same device and input,
/// at the split-K shapes Qwen3-1.7B's prefill takes at depth: 512 query rows, 16 heads over 8
/// KV heads, hd 128, a non-zero `pos_offset`, and enough keys that the default split policy
/// takes 2, 4 and 8 splits. The tile only changes how many query rows a workgroup holds; the
/// kv blocks and fragment order are the same, so any differing byte is a tile bug. This is the
/// accuracy check behind the tuning rows that force the small tile (`attn_flash.force_bm32`).
///
/// The same comparison holds `attn_flash_own` (`attn_flash.row_own`) to `attn_flash_warp`: it
/// only moves O from the shared slab into the loop-carried accumulators, with the same
/// rescale arithmetic, so any differing byte is an accumulator or rescale bug. A shallow, a
/// deep (≥ 8k keys) and a masked-V shape (non-finite K/V left in the padded rows past
/// `kv_len`) are all covered. Without a device address the `_bda` leg keeps the shared-O
/// build, since the accumulator-O kernel has no BDA twin.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_bm32_matches_bm64_bitwise() {
    attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_matches_bm64_bitwise", false);
}

/// [`attn_flash_warp_bm32_matches_bm64_bitwise`] with `attn_flash.fresh_acc` on: the `_fa`
/// twins of the warp tiles, the accumulator-O build and their BDA builds.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise() {
    attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise", true);
}

fn attn_flash_warp_tiles_bitwise(name: &str, fresh_acc: bool) {
    let fresh = if fresh_acc { "true" } else { "false" };
    // Pinned, not left at the defaults: a row may force the small tile or the accumulator-O
    // build on this device.
    let big = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "false");
        v.tune.pin("attn_flash.row_own", "false");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    if !crate::test_has_f16_coopmat(&big, name) {
        return;
    }
    let need = 64 * crate::FLASH_SHARED_PER_ROW;
    if big.max_shared_memory_bytes() < need {
        infr_testkit::note_skip(&format_args!(
            "{name} needs {need} B of shared memory for the 64-row tile, the device has {}",
            big.max_shared_memory_bytes()
        ));
        return;
    }
    let own = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "false");
        v.tune.pin("attn_flash.row_own", "true");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    let small = be_with(|v| {
        v.tune.pin("attn_flash.force_bm32", "true");
        v.tune.pin("attn_flash.row_own", "false");
        v.tune.pin("attn_flash.sg_rows", "false");
        v.tune.pin("attn_flash.gqa_fold", "false");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    assert!(!big.tuning().flash_force_bm32 && !big.tuning().flash_row_own);
    assert!(!own.tuning().flash_force_bm32 && own.tuning().flash_row_own);
    assert!(small.tuning().flash_force_bm32 && !small.tuning().flash_row_own);
    // A hashed fill, so no two heads or rows share a pattern a tile mix-up could hide behind.
    let synth = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    let (nh, nkv, hd) = (16usize, 8usize, 128usize);
    let mut bda_ran = false;
    // (query rows, keys, non-finite K/V in the padded rows past kv_len)
    let cases: &[(usize, usize, bool)] = &[
        (512, 4608, false),
        (512, 8704, false),
        (500, 8692, false),
        (512, 33280, false),
        (128, 8704, true),
    ];
    for &(q_len, kv_len, stale_kv) in cases {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let base_wg = ((mpad / 64) * nh) as u32;
        let splits = big.tuning().flash.count(base_wg, kv_len as u32);
        assert_eq!(splits, small.tuning().flash.count(base_wg, kv_len as u32));
        assert_eq!(splits, own.tuning().flash.count(base_wg, kv_len as u32));
        assert!(
            splits > 1,
            "q={q_len} kv={kv_len} takes {splits} split(s): the case must exercise split-K"
        );
        let padrows = kv_len + 128;
        let q = r16(&synth(q_len * nh * hd, 1));
        let k = r16(&synth(kv_len * nkv * hd, 2));
        let v = r16(&synth(kv_len * nkv * hd, 3));
        // Buffers belong to the backend that allocated them: each gets its own copy of the
        // same bytes, K/V in KvCache buffers so the BDA builds can read them by address.
        let run = |be: &VulkanBackend| -> (Vec<u8>, Option<Vec<u8>>) {
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            if stale_kv {
                // The over-read and the masked V tiles must never let these poison a row.
                for (buf, salt) in [(&mut kp, 0usize), (&mut vp, 1usize)] {
                    for j in kv_len..padrows {
                        let x = if (j + salt) % 2 == 0 {
                            f32::NAN
                        } else {
                            f32::INFINITY
                        };
                        let b = j * nkv * hd;
                        buf[b..b + nkv * hd].fill(x);
                    }
                }
            }
            let (bq, bk, bv) = (upf16(be, &qp), upf16_kv(be, &kp), upf16_kv(be, &vp));
            let flash = |addr| {
                run_flash_bytes(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    addr,
                )
            };
            let bound = flash(None);
            let addr = bk.device_addr().zip(bv.device_addr());
            (bound, addr.map(|a| flash(Some(a))))
        };
        let (b64, d64) = run(&big);
        let (bown, down) = run(&own);
        let (b32, d32) = run(&small);
        let out: &[f32] = bytemuck::cast_slice(&b64);
        assert!(
            out[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "the 64-row output is degenerate (all zero or NaN) at q={q_len} kv={kv_len}"
        );
        assert!(
            b64 == bown,
            "attn_flash_own differs from attn_flash_warp at q={q_len} kv={kv_len} \
             ({splits} splits, stale_kv={stale_kv})"
        );
        assert!(
            b64 == b32,
            "attn_flash_warp_bm32 differs from attn_flash_warp at q={q_len} kv={kv_len} \
             ({splits} splits)"
        );
        match (d64, d32) {
            (Some(d64), Some(d32)) => {
                assert!(
                    d64 == d32,
                    "attn_flash_warp_bm32_bda differs from attn_flash_warp_bda at q={q_len} \
                     kv={kv_len} ({splits} splits)"
                );
                assert!(d64 == b64, "the BDA build differs from the bound one");
                if let Some(down) = down {
                    // With `row_own` on, the device-address leg falls back to the shared-O
                    // `_bda` build (the accumulator-O kernel has no BDA twin), so this is the
                    // same kernel on two backends: a difference is cross-backend drift.
                    assert_eq!(down, d64, "the BDA leg differs across backends");
                }
                bda_ran = true;
            }
            _ => infr_testkit::note_skip(&format_args!(
                "{name} BDA leg, the KV buffers have no device address"
            )),
        }
        println!(
            "{name}: q={q_len} kv={kv_len} splits={splits} stale_kv={stale_kv} \
             warp/own/bm32 bound and BDA identical"
        );
    }
    // The selector must have sent each backend to the build it names, or the compares above
    // compared a kernel with itself.
    let flash_kernels = |be: &VulkanBackend| -> Vec<&'static str> {
        be.built_kernel_names()
            .into_iter()
            .filter(|n| n.starts_with("attn_flash"))
            .collect()
    };
    let want = |names: &[&'static str]| -> Vec<&'static str> {
        let mut v = vec!["attn_flash_combine"];
        v.extend_from_slice(if bda_ran { names } else { &names[..1] });
        // `built_kernel_names` is sorted, and a twin's suffix reorders its pair.
        v.sort_unstable();
        v
    };
    let routed = |names: [&'static str; 2]| names.map(|n| flash_kernel_name(big.tuning(), n));
    assert_eq!(
        flash_kernels(&big),
        want(&routed(["attn_flash_warp", "attn_flash_warp_bda"]))
    );
    assert_eq!(
        flash_kernels(&own),
        want(&routed(["attn_flash_own", "attn_flash_warp_bda"]))
    );
    assert_eq!(
        flash_kernels(&small),
        want(&routed([
            "attn_flash_warp_bm32",
            "attn_flash_warp_bm32_bda"
        ]))
    );
}

/// `attn_flash_sg` (`attn_flash.sg_rows`), whose subgroups each own 16 query rows with O in
/// registers, is bit-identical to the warp flash tiles (`attn_flash_warp`,
/// `attn_flash_warp_bm32`) and `attn_flash_own` (`attn_flash.row_own`) on the same device and
/// input: the same key blocks, split ranges, accumulation orders and softmax include, so any
/// differing byte is a bug in the new build. Covers the split-K shapes Qwen3-1.7B takes at
/// depth, one split, key counts off the 64-key grid, query rows off the 64-row grid, and few
/// rows over many splits, where a split starts past the causal end of some rows. Such a row's
/// partial for that split keeps the max -1e30, and its sum and O are whatever the blocks its
/// subgroup ran left (a subgroup skips a split past all of its rows, where the warp tile may
/// run blocks of it), so they can differ between the builds: the combine must weigh them by
/// exactly 0, which it does when they are finite and the row has a split with a real max. So
/// every partial the combine reads is held finite, those dead ones are counted where a case is
/// built to make them, and every row has a split with a real max.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_sg_matches_warp_bitwise() {
    attn_flash_sg_vs_warp_bitwise("attn_flash_sg_matches_warp_bitwise", false);
}

/// [`attn_flash_sg_matches_warp_bitwise`] with `attn_flash.fresh_acc` on everywhere: the
/// `_fa` twins of `attn_flash_sg`, `attn_flash_warp`, `attn_flash_warp_bm32` and
/// `attn_flash_own` sum a block's P.V in the same order, so they are bit-identical to each
/// other as the plain builds are.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_sg_fa_matches_warp_fa_bitwise() {
    attn_flash_sg_vs_warp_bitwise("attn_flash_sg_fa_matches_warp_fa_bitwise", true);
}

fn attn_flash_sg_vs_warp_bitwise(name: &str, fresh_acc: bool) {
    let fresh = if fresh_acc { "true" } else { "false" };
    let sg = be_with(|v| {
        v.tune.pin("attn_flash.sg_rows", "true");
        v.tune.pin("attn_flash.fresh_acc", fresh);
    });
    if !crate::test_has_f16_coopmat(&sg, name) {
        return;
    }
    let synth = |n: usize, salt: u64| -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    // (force_bm32, row_own, label)
    let refs: &[(&str, &str, &str)] = &[
        ("true", "false", "warp_bm32"),
        ("false", "false", "warp"),
        ("false", "true", "row_own"),
    ];
    let (nh, nkv, hd) = (16usize, 8usize, 128usize);
    // (q_len, kv_len, pinned splits, a split starts past some rows' causal end)
    for &(q_len, kv_len, splits, dead) in &[
        (512usize, 4608usize, None, false),
        (512, 33280, None, false),
        (500, 8692, None, false),
        (70, 70, Some("1"), false),
        (128, 1000, Some("3"), false),
        (192, 777, Some("1"), false),
        (100, 200, Some("8"), true),
        (40, 300, Some("8"), true),
        (150, 400, Some("5"), true),
    ] {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 128;
        let q = r16(&synth(q_len * nh * hd, 1));
        let k = r16(&synth(kv_len * nkv * hd, 2));
        let v = r16(&synth(kv_len * nkv * hd, 3));
        let run = |be: &VulkanBackend, keep: bool| {
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            let (bq, bk, bv) = (upf16(be, &qp), upf16(be, &kp), upf16(be, &vp));
            let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
            run_flash_parts(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                dims,
                FlashStage::Off,
                None,
                keep,
            )
        };
        let with = |extra: &[(&str, &str)], sg_rows: bool| {
            be_with(|t| {
                t.tune
                    .pin("attn_flash.sg_rows", if sg_rows { "true" } else { "false" });
                t.tune.pin("attn_flash.fresh_acc", fresh);
                if let Some(n) = splits {
                    t.tune.pin("attn_flash.splits", n);
                }
                for &(key, val) in extra {
                    t.tune.pin(key, val);
                }
            })
        };
        // Pin `row_own = true` alongside `sg_rows = true` to confirm `sg_rows` takes
        // precedence over `row_own`.
        let sg_be = with(&[("attn_flash.row_own", "true")], true);
        let n_splits = sg_be
            .tuning()
            .flash
            .count(((mpad / 64) * nh) as u32, kv_len as u32) as usize;
        // Single-split dispatches write normalized output directly to `attn` and skip pm/pl.
        let (got, parts) = run(&sg_be, n_splits > 1);
        assert!(
            sg_be.built_kernel_names().contains(&if fresh_acc {
                "attn_flash_sg_fa"
            } else {
                "attn_flash_sg"
            }),
            "{name}: the pin did not route to the sg build"
        );
        let out: &[f32] = bytemuck::cast_slice(&got);
        assert!(
            out[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "{name}: degenerate output at q={q_len} kv={kv_len}"
        );
        let mut deads = 0;
        if let Some((po, pm, pl)) = parts {
            for row in 0..mpad {
                for h in 0..nh {
                    let mut real = false;
                    for s in 0..n_splits {
                        let i = (s * mpad + row) * nh + h;
                        let o = &po[i * hd..(i + 1) * hd];
                        assert!(
                            pm[i].is_finite()
                                && pm[i] >= -1e30
                                && pl[i].is_finite()
                                && pl[i] >= 0.0,
                            "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                             max {} sum {}",
                            pm[i],
                            pl[i]
                        );
                        assert!(
                            o.iter().all(|x| x.is_finite()),
                            "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                             non-finite partial O"
                        );
                        if pm[i] == -1e30 {
                            deads += 1;
                        } else {
                            real = true;
                        }
                    }
                    assert!(
                        real,
                        "{name}: q={q_len} kv={kv_len} row {row} head {h} has no split with a \
                         real max, so the combine would weigh a dead partial"
                    );
                }
            }
        }
        assert_eq!(
            deads > 0,
            dead,
            "{name}: q={q_len} kv={kv_len} ({n_splits} splits): {deads} dead partials"
        );
        for &(bm32, row_own, label) in refs {
            let be = with(
                &[
                    ("attn_flash.force_bm32", bm32),
                    ("attn_flash.row_own", row_own),
                ],
                false,
            );
            let want = run(&be, false).0;
            let n = q_len * nh * hd * 4;
            let diff = got[..n]
                .chunks(4)
                .zip(want[..n].chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert!(
                diff == 0,
                "{name}: attn_flash_sg differs from {label} at \
                 q={q_len} kv={kv_len} in {diff} of {} values",
                n / 4
            );
        }
        println!(
            "{name}: q={q_len} kv={kv_len} ({n_splits} splits, {deads} dead partials) \
             identical to warp, warp_bm32 and row_own"
        );
    }
}

/// Levers 2 & 5 (kv-decode-perf-levers): the shmem-staged `attn_flash_partial` builds compute
/// BIT-IDENTICALLY to the direct (non-staged) `attn_flash_partial` — they differ ONLY in where
/// the K/V f16 the coopmat consumes comes from (a direct descriptor coopMatLoad vs a shmem slab
/// filled by an f16 copy (STAGE) or `native_decode` `dqblk` decode (DEQUANT)); the QK/PV
/// coopMatMulAdd sequence is the SAME order (kf ascends 0,16,32,48… in both), so anything short
/// of bitwise equality is a staging/decoding bug, not a tolerance question. Reference is the
/// DIRECT split-K partial (`attn_flash.warp = false` + forced splits pin Off onto
/// attn_flash_partial, the same kernel the staged builds fork from — NOT the production
/// warp/fused default, whose different accumulation order would make a bitwise compare
/// meaningless).
///
/// Lever 5: staged f16 == direct f16. Lever 2: dequant-in-flash on the quant cache == direct on
/// the dequant_kv_f16 PREPASS output (proving the in-stage `dqblk` decode reproduces the prepass
/// f16 exactly, so the prepass can be skipped). GQA (nkv<nh) + multi-BN-block kv + non-zero
/// pos_offset exercise the head/kv-block addressing (the bound coopmat path has no per-tensor
/// arena base offset — vkb binds the whole cache — so BDA-style base offset-invariance N/A here).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_stage_dequant_parity() {
    use infr_core::DType;
    // Pin Off onto the DIRECT attn_flash_partial (same kernel the staged builds fork from): no
    // register warp, forced split-K partial+combine (n_splits==1 else takes the fused
    // attn_flash). Staged/Dequant force the partial path themselves but read the same splits. A
    // per-backend `Config` value, not an `EnvGuard`: this test and
    // `attn_flash_warp_dequant_parity` both drive `attn_flash.splits`, and while they were
    // env-global one would clear the knob the other was still running under (both failed
    // together, both passed individually). Two backends, two values, no lock, no restore (R7).
    let be = be_with(|v| {
        v.tune.pin("attn_flash.warp", "false");
        v.tune.pin("attn_flash.splits", "2");
    });
    if !crate::test_has_f16_coopmat(&be, "attn_flash_stage_dequant_parity") {
        return;
    }
    if !staged_flash_builds_fit(
        "attn_flash_stage_dequant_parity",
        "attn_flash.stage and attn_flash.dequant",
        be.max_shared_memory_bytes(),
        "nothing left to run",
    ) {
        return;
    }
    let make_vals = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
    let synth = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40)
            .collect::<Vec<u8>>()
    };
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 64; // Off reads tile-pad rows past kv_len (masked; must be finite)
        let bq = {
            let mut v = r16(&make_vals(q_len * nh * hd, 1));
            v.resize(mpad * nh * hd, 0.0);
            upf16(&be, &v)
        };
        let bk = {
            let mut v = r16(&make_vals(kv_len * nkv * hd, 2));
            v.resize(padrows * nkv * hd, 0.0);
            upf16(&be, &v)
        };
        let bv = {
            let mut v = r16(&make_vals(kv_len * nkv * hd, 3));
            v.resize(padrows * nkv * hd, 0.0);
            upf16(&be, &v)
        };
        let direct = run_flash_bytes(
            &be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Off,
            None,
        );
        // sanity: not vacuously all-zero / NaN (a bitwise compare would pass vacuously otherwise)
        let df: &[f32] = bytemuck::cast_slice(&direct);
        assert!(
            df[..q_len * nh * hd]
                .iter()
                .any(|x| x.is_finite() && *x != 0.0),
            "reference flash output degenerate (all zero/NaN)"
        );
        // ---- Lever 5: STAGE (f16) == direct ----
        let staged = run_flash_bytes(
            &be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Stage,
            None,
        );
        assert_eq!(
            direct, staged,
            "`attn_flash.stage` not bit-identical to direct attn_flash_partial \
             (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
        );
        // ---- Lever 2: DEQUANT (quant cache) == direct on the dequant_kv_f16 prepass output ----
        let ne = kv_len * nkv * hd;
        for &(dt, blk) in &[
            (DType::Q4_0, 18usize),
            (DType::Q4_1, 20),
            (DType::Q5_0, 22),
            (DType::Q5_1, 24),
            (DType::Iq4Nl, 18),
        ] {
            let nblk = ne / 32;
            let kq = synth(nblk * blk, 100 + blk);
            let vq = synth(nblk * blk, 200 + blk);
            let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
            let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
            be.upload(bkq.as_ref(), &kq).unwrap();
            be.upload(bvq.as_ref(), &vq).unwrap();
            // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows stay 0 →
            // finite), then the DIRECT partial reads the scratch.
            let ksc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            let vsc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            {
                let rec = be.recorder().unwrap();
                rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                rec.finish().unwrap();
            }
            let deq_ref = run_flash_bytes(
                &be,
                bq.as_ref(),
                ksc.as_ref(),
                vsc.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            let deq_test = run_flash_bytes(
                &be,
                bq.as_ref(),
                bkq.as_ref(),
                bvq.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Dequant(dt),
                None,
            );
            assert_eq!(
                deq_ref, deq_test,
                "`attn_flash.dequant` {dt:?} not bit-identical to direct+prepass \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!("flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
        }
    }
}

/// Lever 2 on the WARP kernel (kv-decode-perf-levers): the register-tiled
/// `attn_flash_warp_deq_*` dequant-in-flash build computes BIT-IDENTICALLY to warp+prepass.
/// Unlike the partial-parity test above (which pins `attn_flash.warp = false` to compare on
/// `attn_flash_partial`), this leaves warp ON: both the reference (warp on the dequant_kv_f16
/// f16 scratch, `Off`) and the test (warp on the quant cache, `Dequant(dt)`) dispatch
/// `attn_flash_warp[_deq]` — proving the in-stage `dqblk` decode reproduces the prepass f16
/// exactly AND the staged QK/PV accumulation order (dcol×kf2 in QK, kf in PV) matches the
/// direct warp path bit-for-bit, so the warp default can skip the prepass while keeping the
/// fast kernel. Forced splits exercise the split-K partial+combine reduce.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_warp_dequant_parity() {
    use infr_core::DType;
    // Leave warp ON (`flash_warp` default `true`). Force split-K so the warp partial+combine
    // reduce is covered in addition to the n_splits==1 warp path. Its own backend, so the knob
    // cannot collide with `attn_flash_stage_dequant_parity` running in parallel.
    let be = be_with(|v| v.tune.pin("attn_flash.splits", "2"));
    if !crate::test_has_f16_coopmat(&be, "attn_flash_warp_dequant_parity") {
        return;
    }
    if !staged_flash_builds_fit(
        "attn_flash_warp_dequant_parity",
        "warp attn_flash.dequant",
        be.max_shared_memory_bytes(),
        "nothing left to run",
    ) {
        return;
    }
    let make_vals = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
    let synth = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40)
            .collect::<Vec<u8>>()
    };
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let padrows = kv_len + 64; // warp reads tile-pad rows past kv_len (masked; must be finite)
        let bq = {
            let mut v = r16(&make_vals(q_len * nh * hd, 1));
            v.resize(mpad * nh * hd, 0.0);
            upf16(&be, &v)
        };
        let ne = kv_len * nkv * hd;
        for &(dt, blk) in &[
            (DType::Q4_0, 18usize),
            (DType::Q4_1, 20),
            (DType::Q5_0, 22),
            (DType::Q5_1, 24),
            (DType::Iq4Nl, 18),
        ] {
            let nblk = ne / 32;
            let kq = synth(nblk * blk, 100 + blk);
            let vq = synth(nblk * blk, 200 + blk);
            let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
            let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
            be.upload(bkq.as_ref(), &kq).unwrap();
            be.upload(bvq.as_ref(), &vq).unwrap();
            // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows 0 →
            // finite), then warp (Off) reads the scratch.
            let ksc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            let vsc = be
                .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            {
                let rec = be.recorder().unwrap();
                rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                rec.finish().unwrap();
            }
            let warp_ref = run_flash_bytes(
                &be,
                bq.as_ref(),
                ksc.as_ref(),
                vsc.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            // sanity: not vacuously all-zero / NaN
            let rf: &[f32] = bytemuck::cast_slice(&warp_ref);
            assert!(
                rf[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "reference warp flash output degenerate (all zero/NaN)"
            );
            let warp_deq = run_flash_bytes(
                &be,
                bq.as_ref(),
                bkq.as_ref(),
                bvq.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Dequant(dt),
                None,
            );
            assert_eq!(
                warp_ref, warp_deq,
                "warp `attn_flash.dequant` {dt:?} not bit-identical to warp+prepass \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!("warp flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
        }
    }
}

/// Run one `attention_prefill_flash_reg` and return the raw f32 output bytes (BITWISE compares).
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_reg_bytes(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    kv_addr: Option<(u64, u64)>,
) -> Vec<u8> {
    run_flash_reg_bytes_br(
        be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, kv_addr, None,
    )
}

/// [`run_flash_reg_bytes`] with the row tile forced to `br` when given.
#[expect(
    clippy::too_many_arguments,
    reason = "one run's inputs, shape and build, which the tests vary one at a time"
)]
fn run_flash_reg_bytes_br(
    be: &VulkanBackend,
    bq: &dyn Buffer,
    bk: &dyn Buffer,
    bv: &dyn Buffer,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
    pos_offset: usize,
    kv_addr: Option<(u64, u64)>,
    br: Option<u32>,
) -> Vec<u8> {
    let mpad = q_len.div_ceil(128) * 128;
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    // Unforced, the recorder picks the tile itself, as a model's run does.
    match br {
        None => rec.attention_prefill_flash_reg(
            bq,
            bk,
            bv,
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            kv_addr,
        ),
        Some(br) => rec.attention_prefill_flash_reg_br(
            bq,
            bk,
            bv,
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            kv_addr,
            br,
        ),
    }
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    bytes
}

/// #74 slice 4 resurrection: the coopmat flash-prefill `-DKV_COOPMAT_BDA` builds (K/V read by 64-bit
/// device address via kv_addr.glsl `KvMat(k_addr)/(v_addr)`) compute BIT-IDENTICALLY to the bound
/// descriptor default — the ONLY change is the KV source (a bound-SSBO coopMatLoad vs a
/// buffer_reference coopMatLoad off the same bytes), the QK/PV coopMatMulAdd order is untouched, so
/// anything short of bytewise equality is an addressing bug. This is the correctness bar for the
/// opt-in flag (on RADV/RDNA3 the BDA arm merely regresses perf; it must never change results).
/// Covers the hd==128 coopmat-prefill kernels gpu_seam hits: the register-O warp default
/// (`attn_flash_warp`), the split-K partial reduce, the non-warp `attn_flash_partial`, the bm=32
/// tile, and the (test-only) register-O `attn_flash_reg`. GQA (nkv<nh), multi-BN-block kv, and a
/// non-zero pos_offset exercise the head/kv addressing the BDA offset must reproduce exactly.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_coopmat_bda_parity() {
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // The four `attention_prefill_flash` build selections, each as its own backend + tier
    // config, `attn_flash.sg_rows` pinned off so the bound build is the BDA one's twin. These
    // used to be four `EnvGuard` cases over ONE backend; the tiers are now
    // resolved at construction, so a case IS a backend (R7 — no env, no serialization).
    let cases: Vec<(VulkanBackend, &str)> = vec![
        (
            be_with(|v| v.tune.pin("attn_flash.sg_rows", "false")),
            "warp (n_splits default)",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.splits", "2");
                v.tune.pin("attn_flash.sg_rows", "false");
            }),
            "warp split-K partial+combine",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.warp", "false");
                v.tune.pin("attn_flash.splits", "2");
            }),
            "non-warp attn_flash_partial",
        ),
        (
            be_with(|v| {
                v.tune.pin("attn_flash.force_bm32", "true");
                v.tune.pin("attn_flash.splits", "2");
                v.tune.pin("attn_flash.sg_rows", "false");
            }),
            "bm=32 tile",
        ),
    ];
    if !crate::test_has_f16_coopmat(&cases[0].0, "attn_flash_coopmat_bda_parity") {
        return;
    }
    for &(q_len, kv_len, nh, nkv) in &[
        (128usize, 512usize, 8usize, 2usize),
        (64, 256, 4, 4),
        (128, 320, 16, 8),
        (192, 500, 2, 1),
    ] {
        let hd = 128usize;
        let pos_offset = kv_len - q_len;
        // `padrows`: pad rows read past kv_len (masked; must be finite/zero).
        let padrows = kv_len + 128;
        // Buffers belong to the backend that allocated them, so each case makes its own set
        // from the SAME synthetic bytes.
        #[expect(
            clippy::type_complexity,
            reason = "Q, K, V and the caches' addresses, a tuple only this closure returns"
        )]
        let mk = |be: &VulkanBackend| -> (
            Box<dyn Buffer>,
            Box<dyn Buffer>,
            Box<dyn Buffer>,
            Option<(u64, u64)>,
        ) {
            let bq = {
                let mut v = r16(&synth(q_len * nh * hd, 1));
                v.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
                upf16(be, &v)
            };
            // K/V in KvCache buffers so both bound and BDA reads hit the same bytes.
            let bk = {
                let mut v = r16(&synth(kv_len * nkv * hd, 2));
                v.resize(padrows * nkv * hd, 0.0);
                upf16_kv(be, &v)
            };
            let bv = {
                let mut v = r16(&synth(kv_len * nkv * hd, 3));
                v.resize(padrows * nkv * hd, 0.0);
                upf16_kv(be, &v)
            };
            let ka = bk
                .device_addr()
                .expect("KvCache K must have a device address");
            let va = bv
                .device_addr()
                .expect("KvCache V must have a device address");
            (bq, bk, bv, Some((ka, va)))
        };

        for (be, label) in &cases {
            let (bq, bk, bv, addr) = mk(be);
            let bound = run_flash_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            let bda = run_flash_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                addr,
            );
            let bf: &[f32] = bytemuck::cast_slice(&bound);
            assert!(
                bf[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "reference flash output degenerate (all zero/NaN) [{label}]"
            );
            assert_eq!(
                bound, bda,
                "`attn_flash.kv_bda` not bit-identical to bound flash [{label}] \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!(
                "flash coopmat BDA parity OK [{label}] q={q_len} kv={kv_len} nh={nh} nkv={nkv}"
            );
        }

        // The (test-only) register-O `attn_flash_reg` kernel, bound vs BDA, on the DEFAULT tier.
        let be = &cases[0].0;
        let (bq, bk, bv, addr) = mk(be);
        let reg_bound = run_flash_reg_bytes(
            be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            None,
        );
        let reg_bda = run_flash_reg_bytes(
            be,
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            addr,
        );
        assert_eq!(
            reg_bound, reg_bda,
            "`attn_flash.kv_bda` not bit-identical to bound attn_flash_reg \
             (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
        );
        println!("flash_reg coopmat BDA parity OK q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
    }
}

/// The coopmat flash prefill gives a non-finite V at a masked key no weight wherever the
/// key is masked for every row a subgroup's P·V tile holds: past `kv_len` (a rewind leaves
/// stale rows there, and the direct-read arms load whole 16-key tiles), and past the
/// causal end of all 16 rows of a subgroup. Planted: `+inf` and NaN rows of V inside
/// `kv_len`, and non-finite K and V rows past it, alone and together. Every row whose
/// reference is finite and whose 16-row group (the whole tile for the `-DSTAGE` builds,
/// whose staged block every subgroup shares) ends before the first planted position must
/// match the host reference. A key inside that group's own causal span still multiplies
/// its V by P = 0 (docs/backlog/masked-v-nan-left.md). Every build is forced through the
/// knobs: each tile of the direct-read kernels and their `-DKV_COOPMAT_BDA` twins, the
/// staged f16 and dequant builds, the register-O kernel, `attn_flash_sg`, `attn_flash_sg_hd64`
/// and the hd=256 `attn_flash_own_bm16_hd256`, with `attn_flash.sg_rows` also on for builds it
/// has no twin of (hd 64 with `attn_flash.warp` off, BDA, staged, dequant, the non-warp
/// partial), which must keep their own kernel; the `attn_flash.fresh_acc` twins of the
/// direct-read builds run the same planted inputs. Each case asserts the build routing really
/// made, which on a device short of shared memory is the small tile ([`flash_routed_build`]);
/// a build the device cannot hold is listed, not run.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_masked_nonfinite_v() {
    const NAME: &str = "attention_prefill_flash_masked_nonfinite_v";
    #[derive(Clone, Copy)]
    enum Path {
        Flash(FlashStage, bool),
        Reg(bool, Option<u32>),
    }
    use infr_core::DType;
    // Every knob the build pick reads is pinned: a tuning row may force the small tile or the
    // accumulator-O build (`radv-rdna3-flash-row-own`) or `attn_flash_sg`, so all are named.
    let pinned = |splits: &str, bm32: bool, warp: bool, sg_rows: bool, fresh_acc: bool| {
        let on = |b: bool| if b { "true" } else { "false" };
        be_with(|v| {
            v.tune.pin("attn_flash.splits", splits);
            v.tune.pin("attn_flash.force_bm32", on(bm32));
            v.tune.pin("attn_flash.row_own", "false");
            v.tune.pin("attn_flash.sg_rows", on(sg_rows));
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.warp", on(warp));
            v.tune.pin("attn_flash.fresh_acc", on(fresh_acc));
        })
    };
    let be = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, false);
    // The same, with `attn_flash.sg_rows` on: its build where it has one, else the build
    // the other knobs pick.
    let be_sg = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, false);
    // The same two with `attn_flash.fresh_acc` on: the `_fa` twin where a build has one.
    let be_fa = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, true);
    let be_sg_fa = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, true);
    if !crate::test_has_f16_coopmat(&be("1", false, true), NAME) {
        return;
    }
    let (off, stage) = (FlashStage::Off, FlashStage::Stage);
    let deq = |dt| Path::Flash(FlashStage::Dequant(dt), false);
    let reg = |bda, br| Path::Reg(bda, br);
    let flash = |stage, bda| Path::Flash(stage, bda);
    // (the build the case covers on a device with 64 KB of shared memory, backend, head
    // dim, path). Every tile, BDA, staged, dequant and register-O build is forced through
    // the knobs rather than left to the device's tuning.
    let cases: Vec<(&str, VulkanBackend, usize, Path)> = vec![
        ("attn_flash", be("1", false, true), 64, flash(off, false)),
        (
            "attn_flash_bm32",
            be("1", true, true),
            64,
            flash(off, false),
        ),
        (
            "attn_flash_warp",
            be("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bda",
            be("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_warp_bm32",
            be("2", true, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bm32_bda",
            be("2", true, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial",
            be("3", false, false),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_partial_bda",
            be("3", false, false),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial_bm32",
            be("2", true, false),
            64,
            flash(off, false),
        ),
        (
            "attn_flash_partial_bm32_bda",
            be("2", true, false),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial_stage",
            be("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_partial_stage_bm32",
            be("2", true, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_warp_deq_q4_0",
            be("2", false, true),
            128,
            deq(DType::Q4_0),
        ),
        (
            "attn_flash_warp_deq_q5_1_bm32",
            be("2", true, true),
            128,
            deq(DType::Q5_1),
        ),
        (
            "attn_flash_partial_deq_q4_1",
            be("2", false, false),
            128,
            deq(DType::Q4_1),
        ),
        (
            "attn_flash_partial_deq_q5_0_bm32",
            be("2", true, false),
            128,
            deq(DType::Q5_0),
        ),
        (
            "attn_flash_warp_fa",
            be_fa("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bda_fa",
            be_fa("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_warp_bm32_fa",
            be_fa("2", true, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bm32_bda_fa",
            be_fa("2", true, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_sg_fa",
            be_sg_fa("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_sg_hd64_fa",
            be_sg_fa("1", false, true),
            64,
            flash(off, false),
        ),
        // `attn_flash.fresh_acc` on where a build has no twin: the staged build keeps its own.
        (
            "attn_flash_partial_stage",
            be_fa("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_sg",
            be_sg("2", false, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_sg",
            be_sg("1", true, true),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_sg_hd64",
            be_sg("1", false, true),
            64,
            flash(off, false),
        ),
        // `attn_flash.sg_rows` on where attn_flash_sg has no build: the other knobs' pick.
        (
            "attn_flash",
            be_sg("1", false, false),
            64,
            flash(off, false),
        ),
        (
            "attn_flash_warp_bda",
            be_sg("2", false, true),
            128,
            flash(off, true),
        ),
        (
            "attn_flash_partial",
            be_sg("3", false, false),
            128,
            flash(off, false),
        ),
        (
            "attn_flash_partial_stage",
            be_sg("2", false, true),
            128,
            flash(stage, false),
        ),
        (
            "attn_flash_warp_deq_q4_0",
            be_sg("2", false, true),
            128,
            deq(DType::Q4_0),
        ),
        (
            "attn_flash_reg",
            be("2", false, true),
            128,
            reg(false, None),
        ),
        (
            "attn_flash_reg_bda",
            be("2", false, true),
            128,
            reg(true, None),
        ),
        (
            "attn_flash_reg_br64",
            be("2", false, true),
            128,
            reg(false, Some(64)),
        ),
        (
            "attn_flash_reg_br64_bda",
            be("2", false, true),
            128,
            reg(true, Some(64)),
        ),
        (
            "attn_flash_own_bm16_hd256",
            be("2", false, true),
            256,
            flash(off, false),
        ),
    ];
    let mut covered = Vec::new();
    let mut not_buildable = Vec::new();
    for (intended, be, hd, path) in &cases {
        let (be, hd) = (be, *hd);
        let shared = be.max_shared_memory_bytes();
        // Every shape below has at least 64 rows, so one tile pick serves them all.
        let kernel = flash_routed_build(intended, shared, 64, be.tuning().flash_force_bm32);
        // On a 64 KB device every case runs the build it names.
        if shared >= 64 * 1024 {
            assert_eq!(
                kernel, *intended,
                "{intended}: the case's knobs route elsewhere"
            );
        }
        // A build whose shared memory the device lacks cannot be created on it (e.g. the
        // `-DSTAGE` 32-row tile on a 32 KB device, which the adapter and recorder now reject).
        if flash_build_shared_bytes(&kernel) > shared {
            not_buildable.push(kernel);
            continue;
        }
        // Rows a masked key must span to be zeroed: a subgroup's 16, or the whole tile for
        // the `-DSTAGE` builds, whose staged block every subgroup shares.
        let group = if kernel.contains("_stage") || kernel.contains("_deq_") {
            if kernel.contains("_bm32") { 32 } else { 64 }
        } else {
            16
        };
        for &(q_len, kv_len, nh, nkv) in &[
            (100usize, 300usize, 4usize, 2usize),
            (192, 500, 2, 1),
            (64, 200, 4, 4),
        ] {
            let pos = kv_len - q_len;
            let rw = nkv * hd;
            let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
            let mut qp = q.clone();
            qp.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
            let bq = upf16(be, &qp);
            let rows = kv_len + 128;
            for (inside, stale) in [(true, false), (false, true), (true, true)] {
                let mut kc = k.clone();
                let mut vc = v.clone();
                let first = pos + q_len * 3 / 4;
                if inside {
                    plant_row(&mut vc, rw, first, f32::INFINITY);
                    plant_row(&mut vc, rw, pos + q_len - 1, f32::NAN);
                }
                let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, 0, 0.0);
                kc.resize(rows * rw, 0.0);
                vc.resize(rows * rw, 0.0);
                if stale {
                    for j in kv_len..rows {
                        let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                        plant_row(&mut kc, rw, j, x);
                        plant_row(&mut vc, rw, j, x);
                    }
                }
                let (bk, bv, want) = match *path {
                    // A quantized cache: plant a non-finite scale in every block of a row,
                    // and take the reference from the prepass dequant of the same blocks.
                    Path::Flash(FlashStage::Dequant(dt), _) => {
                        let mut kq = quant_rows(dt, rows * rw, 1);
                        let mut vq = quant_rows(dt, rows * rw, 2);
                        if inside {
                            plant_quant_row(&mut vq, dt, rw, first);
                            plant_quant_row(&mut vq, dt, rw, pos + q_len - 1);
                        }
                        if stale {
                            for j in kv_len..rows {
                                plant_quant_row(&mut kq, dt, rw, j);
                                plant_quant_row(&mut vq, dt, rw, j);
                            }
                        }
                        let up = |b: &[u8]| {
                            let buf = be.alloc(b.len(), BufferUsage::KvCache).unwrap();
                            be.upload(buf.as_ref(), b).unwrap();
                            buf
                        };
                        let (bk, bv) = (up(&kq), up(&vq));
                        let kf = dequant_to_host(be, dt, bk.as_ref(), kv_len * rw);
                        let vf = dequant_to_host(be, dt, bv.as_ref(), kv_len * rw);
                        let want = attn_kv_cpu(&q, &kf, &vf, q_len, nh, nkv, hd, pos, 0, 0.0);
                        (bk, bv, want)
                    }
                    _ => (upf16_kv(be, &kc), upf16_kv(be, &vc), want),
                };
                let addr = Some((bk.device_addr().unwrap(), bv.device_addr().unwrap()));
                let bytes = match *path {
                    Path::Flash(stage, bda) => run_flash_bytes(
                        be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        stage,
                        addr.filter(|_| bda),
                    ),
                    Path::Reg(bda, br) => run_flash_reg_bytes_br(
                        be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        addr.filter(|_| bda),
                        br,
                    ),
                };
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let label = format!(
                    "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} inside={inside} \
                     stale={stale}"
                );
                let skip = |row: usize| inside && (row | (group - 1)) + pos >= first;
                let (compared, poisoned) =
                    finite_rows_match(&label, &got[..q_len * nh * hd], &want, hd, nh, 5e-3, skip);
                println!("{label}: {compared} slices match, {poisoned} poisoned");
                assert_eq!(
                    compared > 0,
                    (0..q_len).any(|r| !skip(r)),
                    "{label}: rows compared"
                );
                assert_eq!(poisoned > 0, inside, "{label}: planting");
            }
        }
        // The build routing picked: the only flash prefill kernel this case's backend made.
        let built = flash_builds(be);
        assert_eq!(
            built,
            std::slice::from_ref(&kernel),
            "{intended}: routing built {built:?}, expected {kernel}"
        );
        covered.push(kernel);
    }
    println!("covered: {covered:?}");
    println!("not buildable on this device: {not_buildable:?}");
    // Only a device short of shared memory may leave a case out, so an over-estimate of a
    // build's size cannot hide cases where every build fits.
    let shared = cases[0].1.max_shared_memory_bytes();
    assert!(
        not_buildable.is_empty() || shared < 64 * 1024,
        "{not_buildable:?} left out on a {shared} B device"
    );
    assert!(!covered.is_empty());
}

/// The flash prefill kernels (not the combine) `be` has built, sorted.
fn flash_builds(be: &VulkanBackend) -> Vec<String> {
    let mut v: Vec<String> = be
        .shared
        .kernels
        .lock()
        .unwrap()
        .keys()
        .filter(|n| n.starts_with("attn_flash") && **n != "attn_flash_combine")
        .map(|n| n.to_string())
        .collect();
    v.sort();
    v
}

/// The shared memory the flash prefill build `name` needs, by the recorder's tile sizes
/// ([`flash_tile_shared_bytes`], [`flash_own_tile_shared_bytes`],
/// [`flash_fold_tile_shared_bytes`], [`flash_reg_tile_shared_bytes`]).
fn flash_build_shared_bytes(name: &str) -> u32 {
    // A fresh-accumulator twin has its plain build's shared memory.
    let name = name.strip_suffix("_fa").unwrap_or(name);
    if name.starts_with("attn_flash_reg") {
        flash_reg_tile_shared_bytes(if name.contains("_br64") { 64 } else { 128 })
    } else if name == "attn_flash_sg" || name == "attn_flash_sg_hd64" {
        FLASH_SG_SHARED_BYTES
    } else if name.starts_with("attn_flash_own") {
        let bm = if name.contains("_bm16") {
            16
        } else if name.contains("_bm32") {
            32
        } else {
            64
        };
        if name.contains("_fold") {
            flash_fold_tile_shared_bytes(bm)
        } else {
            flash_own_tile_shared_bytes(bm)
        }
    } else {
        let bm = if name.contains("_bm32") { 32 } else { 64 };
        flash_tile_shared_bytes(bm, name.contains("_stage") || name.contains("_deq_"))
    }
}

/// `attn_flash.fresh_acc` routes each hd=128 coopmat build of the bound and BDA f16 paths to
/// its `_fa` twin and every other flash build to itself, and off routes every build to
/// itself.
#[test]
fn flash_kernel_routes_the_direct_builds_to_their_twins() {
    let with = |on: bool| crate::tuning::Tuning {
        flash_fresh_acc: on,
        ..Default::default()
    };
    let (off, on) = (with(false), with(true));
    let spv: &[u32] = &[];
    let routed = |t: &crate::tuning::Tuning, n: &'static str| flash_kernel(t, (n, spv)).0;
    let twinned = [
        "attn_flash_sg",
        "attn_flash_own",
        "attn_flash_own_bm32",
        "attn_flash_own_bm16",
        "attn_flash_own_fold",
        "attn_flash_own_fold_bm32",
        "attn_flash_own_fold_bm16",
        "attn_flash_warp",
        "attn_flash_warp_bm32",
        "attn_flash_warp_bda",
        "attn_flash_warp_bm32_bda",
        "attn_flash_own_bm16_hd256",
        "attn_flash_own_fold_hd256",
        "attn_flash_own_fold_bm32_hd256",
        "attn_flash_own_fold_bm16_hd256",
    ];
    for name in twinned {
        assert_eq!(routed(&off, name), name);
        let twin = routed(&on, name);
        assert_eq!(twin, format!("{name}_fa"));
        assert!(
            crate::precision_table::BUILT_STEMS.contains(&twin),
            "`{twin}` is not built"
        );
        // The spv returned is the twin's, not the plain build's.
        let words = crate::kernels::attn_flash_fresh_acc_spv(name)
            .expect("a twin")
            .1;
        assert!(!words.is_empty());
        assert_eq!(flash_kernel(&on, (name, spv)).1.as_ptr(), words.as_ptr());
    }
    for name in [
        "attn_flash_own_bm16_hd256_deq_q4_0",
        "attn_flash",
        "attn_flash_bm32",
        "attn_flash_partial",
        "attn_flash_partial_bm32",
        "attn_flash_partial_bda",
        "attn_flash_partial_stage",
        "attn_flash_partial_stage_bm32",
        "attn_flash_partial_deq_q4_0",
        "attn_flash_warp_deq_q4_0",
        "attn_flash_warp_deq_q5_1_bm32",
        "attn_flash_cm2",
    ] {
        assert_eq!(routed(&off, name), name);
        assert_eq!(routed(&on, name), name);
    }
}

/// The GQA fold's tile-fill gate ([`flash_fold_plan`]) and split-count raise
/// ([`crate::tuning::AttnSplit::fold_count`]): the folded rows (`rows * g`) pick the
/// 16/32/64-row build they fill, the split count rises to cover the device from the shrunken
/// grid (including on 32 KB AMD Windows where `attn_flash.sg_rows` is on), and the shapes the
/// fold cannot fill (or fill too sparsely) decline so the adapter keeps the unfolded row gate.
#[test]
fn flash_fold_plan_fills_the_tile_and_the_device() {
    let mut t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    t.flash_gqa_fold = true;
    let (shared, cu) = (64 * 1024, 96u32);
    let plan = |t: &crate::tuning::Tuning, rows, nh, nkv, kv| {
        flash_fold_plan(t, shared, cu, rows, nh, nkv, kv)
    };
    // Qwen3-8B's group is 4 (8 rows × 4 = 32 folded rows → the 32-row build; 2 and 4 rows take
    // the 16-row build); Qwen3-30B-A3B's is 8 (8 rows fill the 64-row build); Qwen3-1.7B's 2
    // (16 rows fill 32, 8 rows fill 16).
    assert_eq!(plan(&t, 8, 32, 8, 32_000).map(|p| p.0), Some(32));
    assert_eq!(plan(&t, 4, 32, 8, 32_000).map(|p| p.0), Some(16));
    assert_eq!(plan(&t, 2, 32, 8, 32_000).map(|p| p.0), Some(16));
    assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(64));
    assert_eq!(plan(&t, 16, 16, 8, 32_000).map(|p| p.0), Some(32));
    assert_eq!(plan(&t, 8, 16, 8, 32_000).map(|p| p.0), Some(16));
    // 1 tile × 4 KV heads is 4 workgroups; CU alignment snaps 32 splits to 24 (96 WGs = 1 × 96
    // CUs) to avoid a 33%-full tail wave.
    let (_, splits) = plan(&t, 8, 32, 4, 32_000).expect("the MoE's 8-row suffix fills a tile");
    assert_eq!(splits, 24);
    assert!(4 * splits >= cu, "the folded grid must cover the device");
    // Qwen3-8B pp2/pp4 at 16k/32k: 1 tile × 8 KV heads = 8 workgroups → CU-aligned to 24
    // splits (192 workgroups = exact 2 × 96 CUs).
    for (rows, kv) in [(2, 16_384), (4, 16_384), (2, 32_768), (4, 32_768)] {
        let (bm, s) = plan(&t, rows, 32, 8, kv).expect("8B pp2/pp4 fills bm16");
        assert_eq!(bm, 16);
        assert_eq!(s, 24);
        assert!(8 * s >= cu);
    }
    // On RX 7900 XTX AMD Windows (32 KB shared, `attn_flash.sg_rows = true` and
    // `attn_flash.gqa_fold = true` by default), the 64-row fold tile (37632 B) does not fit
    // so MoE pp8 drops to bm32 (18816 B, 2 tiles × 4 KV = 8 wg) and aligns splits to 24
    // (192 wg = exact 2 × 96 CUs); unfolded pp64+ returns None so it stays on `attn_flash_sg`.
    let win = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin");
    assert!(win.flash_sg_rows, "rx7900xtx-amdwin defaults sg_rows on");
    assert!(win.flash_gqa_fold, "rx7900xtx-amdwin defaults gqa_fold on");
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 8, 32, 4, 32_768),
        Some((32, 24))
    );
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 2, 32, 8, 32_768),
        Some((16, 24))
    );
    assert_eq!(
        flash_fold_plan(&win, 32 * 1024, cu, 64, 32, 8, 32_768),
        None
    );
    // `force_bm32` holds 64-row fold tiles to 32 even at 64 KB.
    t.flash_force_bm32 = true;
    assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(32));
    t.flash_force_bm32 = false;
    // A tiny shared-memory limit (< 16 * 588 = 9408 B) declines cleanly.
    assert_eq!(flash_fold_plan(&t, 8 * 1024, cu, 2, 32, 8, 32_000), None);
    // Declines: the switch off, 64+ rows (a full unfolded tile), a span under the flash
    // floor, an MHA group (nothing to fold), one row, a group that does not divide the tile,
    // and a grid even the split ceiling leaves under the device (one KV head at 8k keys).
    let mut off = t.clone();
    off.flash_gqa_fold = false;
    assert_eq!(flash_fold_plan(&off, shared, cu, 8, 32, 4, 32_000), None);
    assert_eq!(plan(&t, 64, 32, 8, 32_000), None);
    assert_eq!(plan(&t, 8, 32, 8, 8_191), None);
    assert_eq!(plan(&t, 8, 32, 32, 32_000), None);
    assert_eq!(plan(&t, 1, 32, 8, 32_000), None);
    assert_eq!(plan(&t, 3, 12, 4, 32_000), None);
    assert_eq!(plan(&t, 2, 16, 1, 8_192), None);
    // `attn_flash.min_kv_deep` shifts the deep-kv floor of `flash_fold_plan`.
    t.flash_min_kv_deep = 4_096;
    assert_eq!(plan(&t, 8, 32, 8, 4_095), None);
    assert_eq!(plan(&t, 8, 32, 8, 4_096).map(|p| p.0), Some(32));
    t.flash_min_kv_deep = 16_384;
    assert_eq!(plan(&t, 8, 32, 8, 8_192), None);
    assert_eq!(plan(&t, 8, 32, 8, 16_384).map(|p| p.0), Some(32));
    // `attn_flash.fold_max_splits` caps the raised split count: 8B pp2 at 32k keys takes 24
    // splits at the default ceiling, 12 (the CU-wave step) under a ceiling of 16; on the MoE's
    // 8-row shape (nh=32, nkv=4), bm=64's 4-workgroup grid no longer fills 96 CUs under cap 16,
    // so it steps down to bm=32 (8 base WGs × 12 splits = 96 WGs), while pp2 at bm=16 (4 base
    // WGs × 16 = 64 < 96) cannot step down further and declines.
    let tuned = |tune: &str| {
        let mut t =
            crate::tuning::tests::fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", tune)]);
        t.flash_gqa_fold = true;
        t
    };
    assert_eq!(plan(&t, 2, 32, 8, 32_768), Some((16, 24)));
    let cap16 = tuned("attn_flash.fold_max_splits=16");
    assert_eq!(plan(&cap16, 2, 32, 8, 32_768), Some((16, 12)));
    assert_eq!(plan(&cap16, 8, 32, 4, 32_000), Some((32, 12)));
    assert_eq!(plan(&cap16, 2, 32, 4, 32_000), None);
    // `attn_flash.fold_kv_per_split` floors the keys a split covers: on 32 CUs, 8B pp2 at 32k
    // keys takes 8 splits at the default 256, 4 at 8192.
    assert_eq!(
        flash_fold_plan(&t, shared, 32, 2, 32, 8, 32_768),
        Some((16, 8))
    );
    let kv8k = tuned("attn_flash.fold_kv_per_split=8192");
    assert_eq!(
        flash_fold_plan(&kv8k, shared, 32, 2, 32, 8, 32_768),
        Some((16, 4))
    );
}

/// High-GQA / low-`nkv` shapes step `flash_fold_plan` down to a smaller tile when `bm = 64`
/// (or `bm = 32`) shrinks `base_wg` below what `fold_max_splits` can spread across `compute_units`,
/// while shapes whose `bm = 64` grid already fills the GPU keep `bm = 64`.
#[test]
fn flash_fold_plan_steps_down_bm_to_fill_compute_units() {
    let mut t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
    t.flash_gqa_fold = true;
    let (shared, cu) = (64 * 1024, 96u32);
    // ERNIE-4.5-0.3B (nh=16, nkv=2, g=8) at rows=8: bm=64 gives base_wg=2 (2 * 32 = 64 < 96),
    // so it steps down to bm=32 (base_wg=4, 4 * 24 = 96 >= 96).
    assert_eq!(
        flash_fold_plan(&t, shared, cu, 8, 16, 2, 16_384),
        Some((32, 24))
    );
    // ERNIE-4.5-0.3B at rows=4: bm=32 gives base_wg=2 (64 < 96), so it steps down to bm=16
    // (base_wg=4, 4 * 24 = 96 >= 96).
    assert_eq!(
        flash_fold_plan(&t, shared, cu, 4, 16, 2, 16_384),
        Some((16, 24))
    );
    // ERNIE-4.5-0.3B at rows=16 already fills 96 CUs at bm=64 (base_wg=4, 4 * 24 = 96).
    assert_eq!(
        flash_fold_plan(&t, shared, cu, 16, 16, 2, 16_384),
        Some((64, 24))
    );
    // Qwen3-30B-A3B (nh=32, nkv=4, g=8) at rows=8 already fills 96 CUs at bm=64
    // (base_wg=4, 4 * 24 = 96), so it keeps bm=64.
    assert_eq!(
        flash_fold_plan(&t, shared, cu, 8, 32, 4, 16_384),
        Some((64, 24))
    );
}

/// The recorder's flash tile picks ([`flash_bm`], [`flash_reg_br`]) and sizes on a 32 KB
/// device (the AMD Windows driver's limit) and a 64 KB one, and [`flash_routed_build`]'s
/// names for them: the small tiles at 32 KB, the 16-row tile for small `attn_flash_own`
/// prefills, and the staged 32-row tile unbuildable at 32 KB.
#[test]
fn flash_tile_picks_follow_the_shared_limit() {
    let (k32, k64) = (32 * 1024, 64 * 1024);
    assert_eq!(flash_bm(k64, 64, false, false), 64);
    assert_eq!(flash_bm(k64, 63, false, false), 32);
    assert_eq!(flash_bm(k64, 512, true, false), 32);
    assert_eq!(flash_bm(k32, 512, false, false), 32);
    // `row_own` (`attn_flash_own`) has a 16-row build for small prefills (n <= 16); the
    // warp/partial builds only exist at 32 and 64.
    assert_eq!(flash_bm(k64, 16, false, true), 16);
    assert_eq!(flash_bm(k64, 8, false, true), 16);
    assert_eq!(flash_bm(k32, 16, false, true), 16);
    assert_eq!(flash_bm(k64, 17, false, true), 32);
    assert_eq!(flash_bm(k64, 16, false, false), 32);
    // The accumulator-O tile's 37632 B fits a 40 KB device where the shared-O one's 62208 B
    // does not, so the smaller figure is the one the pick must read.
    assert_eq!(flash_bm(40 * 1024, 64, false, false), 32);
    assert_eq!(flash_bm(40 * 1024, 64, false, true), 64);
    assert_eq!(flash_reg_br(k64), 128);
    assert_eq!(flash_reg_br(k32), 64);
    let small = |n| flash_routed_build(n, k32, 64, false);
    assert_eq!(small("attn_flash"), "attn_flash_bm32");
    assert_eq!(small("attn_flash_warp_bda"), "attn_flash_warp_bm32_bda");
    assert_eq!(small("attn_flash_own"), "attn_flash_own_bm32");
    assert_eq!(
        flash_routed_build("attn_flash_own", k64, 16, false),
        "attn_flash_own_bm16"
    );
    assert_eq!(
        small("attn_flash_partial_stage"),
        "attn_flash_partial_stage_bm32"
    );
    assert_eq!(
        small("attn_flash_warp_deq_q4_0"),
        "attn_flash_warp_deq_q4_0_bm32"
    );
    assert_eq!(small("attn_flash_reg"), "attn_flash_reg_br64");
    assert_eq!(small("attn_flash_reg_bda"), "attn_flash_reg_br64_bda");
    assert_eq!(small("attn_flash_reg_br64"), "attn_flash_reg_br64");
    for n in [
        "attn_flash",
        "attn_flash_warp_bda",
        "attn_flash_reg",
        "attn_flash_own",
    ] {
        assert_eq!(flash_routed_build(n, k64, 64, false), n);
    }
    assert_eq!(
        flash_routed_build("attn_flash_partial_bm32_bda", k64, 64, true),
        "attn_flash_partial_bm32_bda"
    );
    assert!(flash_build_shared_bytes("attn_flash_partial_stage_bm32") > k32);
    assert!(flash_build_shared_bytes("attn_flash_warp_bm32_bda") <= k32);
    assert!(flash_build_shared_bytes("attn_flash_reg_br64") <= k32);
    assert_eq!(flash_build_shared_bytes("attn_flash_own"), 64 * 588);
    assert_eq!(flash_build_shared_bytes("attn_flash_own_bm32"), 32 * 588);
    assert_eq!(flash_build_shared_bytes("attn_flash_own_bm16"), 16 * 588);
    assert_eq!(
        flash_build_shared_bytes("attn_flash_own_bm16_hd256"),
        16 * 588
    );
    assert_eq!(flash_build_shared_bytes("attn_flash_own_fold"), 64 * 588);
    assert_eq!(
        flash_build_shared_bytes("attn_flash_own_fold_bm32"),
        32 * 588
    );
    assert_eq!(
        flash_build_shared_bytes("attn_flash_own_fold_bm16"),
        16 * 588
    );
    for n in [
        "attn_flash_warp",
        "attn_flash_partial_stage",
        "attn_flash_reg",
    ] {
        assert!(flash_build_shared_bytes(n) <= k64, "{n}");
    }
}

/// Exact shared-memory byte counts for unstaged vs `-DSTAGE`/`-DDEQUANT` flash tiles at `BM=32`
/// and `BM=64`, and the checked tile/stage selection across 64 KB, 32 KB and tiny (< 31,104 B)
/// devices.
#[test]
fn staged_flash_tile_is_gated_on_shared_memory_limit() {
    let (k16, k32, k64) = (16 * 1024, 32 * 1024, 64 * 1024);

    // Exact shared-memory byte counts matching `attn_flash_{partial,warp}.comp`:
    // - Unstaged (`FlashStage::Off`): `972 * BM` B (31,104 B at BM=32, 62,208 B at BM=64).
    // - Staged/dequant (`-DSTAGE` / `-DDEQUANT`): `908 * BM + 4096` B (33,152 B at BM=32,
    //   62,208 B at BM=64).
    assert_eq!(flash_tile_shared_bytes(32, false), 31_104);
    assert_eq!(flash_tile_shared_bytes(64, false), 62_208);
    assert_eq!(flash_tile_shared_bytes(32, true), 33_152);
    assert_eq!(flash_tile_shared_bytes(64, true), 62_208);
    assert_eq!(flash_min_shared_bytes(), 31_104);

    // Exact boundary checks on `flash_tile_fits`.
    assert!(!flash_tile_fits(31_103, 32, false));
    assert!(flash_tile_fits(31_104, 32, false));
    assert!(flash_tile_fits(k32, 32, false));
    assert!(!flash_tile_fits(k32, 32, true));
    assert!(!flash_tile_fits(33_151, 32, true));
    assert!(flash_tile_fits(33_152, 32, true));
    assert!(!flash_tile_fits(62_207, 64, false));
    assert!(flash_tile_fits(62_208, 64, false));
    assert!(!flash_tile_fits(62_207, 64, true));
    assert!(flash_tile_fits(62_208, 64, true));

    // 32 KB device (e.g. MoltenVK / AMD Windows): staged BM=32 (33,152 B) is rejected,
    // `FlashStage::Stage` falls back cleanly to `FlashStage::Off`, and unstaged BM=32 (31,104 B)
    // is selected. `FlashStage::Dequant` is kept untouched by `resolve_flash_stage` (quantized
    // buffers cannot be read as f16; the adapter gates it off in `flash_dequant_fmt` and
    // `flash_bm_checked` rejects it in the recorder).
    assert_eq!(flash_bm_checked(128, k32, 64, false, false, true), None);
    assert_eq!(flash_bm_checked(128, k32, 32, false, false, true), None);
    assert_eq!(resolve_flash_stage(k32, FlashStage::Stage), FlashStage::Off);
    assert_eq!(
        flash_bm_checked(128, k32, 64, false, false, false),
        Some(32)
    );
    assert_eq!(
        resolve_flash_stage(k32, FlashStage::Dequant(infr_core::DType::Q4_0)),
        FlashStage::Dequant(infr_core::DType::Q4_0)
    );

    // 64 KB device: BM=64 is chosen for both unstaged and staged full tiles, and
    // `FlashStage::Stage` stays enabled.
    assert_eq!(
        flash_bm_checked(128, k64, 64, false, false, false),
        Some(64)
    );
    assert_eq!(flash_bm_checked(128, k64, 64, false, false, true), Some(64));
    assert_eq!(flash_bm_checked(128, k64, 64, true, false, true), Some(32));
    assert_eq!(
        resolve_flash_stage(k64, FlashStage::Stage),
        FlashStage::Stage
    );

    // Tiny (< 31,104 B) device: even unstaged BM=32 is rejected cleanly.
    assert_eq!(flash_bm_checked(128, 31_103, 64, false, false, false), None);
    assert_eq!(flash_bm_checked(128, k16, 64, false, false, false), None);
    assert_eq!(flash_bm_checked(128, k16, 64, false, false, true), None);
    assert_eq!(
        resolve_flash_stage(k16, FlashStage::Stage),
        FlashStage::Stage
    );
}

/// The hd=256 flash build (`attn_flash_own_bm16_hd256`) is `BM=16` at 9,408 B shared: admitted by
/// `flash_bm_checked` at exactly that budget (below the hd<=128 31,104 B floor), only unstaged,
/// and refused for a head dim between the two builds.
#[test]
fn flash_hd256_tile_is_bm16_and_fits_32kb() {
    let (k32, k64) = (32 * 1024, 64 * 1024);
    assert_eq!(crate::recorder::ATTN_FLASH_MAX_HD, 128);
    assert_eq!(crate::recorder::ATTN_FLASH_HD256_MAX_HD, 256);
    assert_eq!(crate::recorder::FLASH_HD256_BM, 16);
    assert_eq!(crate::recorder::flash_hd256_tile_shared_bytes(), 9_408);
    assert_eq!(
        crate::recorder::flash_hd256_tile_shared_bytes(),
        16 * crate::FLASH_OWN_SHARED_PER_ROW
    );
    for shared in [32 * 1024, 64 * 1024] {
        // BM=16 regardless of the requested tile / row-own knobs; staged (dequant-in-flash)
        // needs 12,480 B and fits both 32 KB and 64 KB.
        assert_eq!(
            flash_bm_checked(256, shared, 64, false, false, false),
            Some(16)
        );
        assert_eq!(
            flash_bm_checked(256, shared, 1, false, false, false),
            Some(16)
        );
        assert_eq!(
            flash_bm_checked(256, shared, 64, true, true, false),
            Some(16)
        );
        assert_eq!(
            flash_bm_checked(256, shared, 64, false, false, true),
            Some(16)
        );
    }
    // The budget is the hd=256 tile's own: 9,408 B unstaged, 12,480 B dequant-staged.
    assert_eq!(
        flash_bm_checked(256, 9_408, 64, false, false, false),
        Some(16)
    );
    assert_eq!(flash_bm_checked(256, 9_407, 64, false, false, false), None);
    assert_eq!(crate::recorder::flash_hd256_deq_shared_bytes(), 12_480);
    assert_eq!(
        flash_bm_checked(256, 12_480, 64, false, false, true),
        Some(16)
    );
    assert_eq!(flash_bm_checked(256, 12_479, 64, false, false, true), None);
    assert!(k32 > crate::recorder::flash_hd256_tile_shared_bytes());
    // No build for other head dims past ATTN_FLASH_MAX_HD: 129..=255 and > 256 stay refused.
    for hd in [129, 192, 255, 257, 512] {
        assert_eq!(flash_bm_checked(hd, k64, 64, false, true, false), None);
    }
}

/// `n` elements of a GGUF block cache of `dt` (Q4_0, Q4_1, Q5_0 or Q5_1) with finite, small
/// values: a scale of 0.03, a minimum of -0.1 where the format has one, pseudo-random codes.
fn quant_rows(dt: infr_core::DType, n: usize, salt: usize) -> Vec<u8> {
    use infr_core::DType;
    let (blk, has_m, has_qh) = match dt {
        DType::Q4_0 => (18, false, false),
        DType::Q4_1 => (20, true, false),
        DType::Q5_0 => (22, false, true),
        DType::Q5_1 => (24, true, true),
        _ => unreachable!("quant_rows: {dt:?}"),
    };
    let mut out = Vec::with_capacity(n / 32 * blk);
    for b in 0..n / 32 {
        out.extend_from_slice(&half::f16::from_f32(0.03).to_bits().to_le_bytes());
        if has_m {
            out.extend_from_slice(&half::f16::from_f32(-0.1).to_bits().to_le_bytes());
        }
        // qh (Q5 formats) and the packed codes.
        for i in 0..if has_qh { 20 } else { 16 } {
            out.push((((b * 31 + i * 7 + salt * 13) * 2654435761usize) >> 9) as u8);
        }
    }
    out
}

/// Sets the scale of every block of cache row `j` (`rw` elements a row) to `+inf`, so the
/// row dequantizes to infinities and NaNs.
fn plant_quant_row(cache: &mut [u8], dt: infr_core::DType, rw: usize, j: usize) {
    let blk = match dt {
        infr_core::DType::Q4_0 => 18,
        infr_core::DType::Q4_1 => 20,
        infr_core::DType::Q5_0 => 22,
        _ => 24,
    };
    for b in j * rw / 32..(j + 1) * rw / 32 {
        cache[b * blk..b * blk + 2].copy_from_slice(&half::f16::INFINITY.to_bits().to_le_bytes());
    }
}

/// The first `n` elements of the block cache `src`, through the prepass dequant, on the host.
fn dequant_to_host(
    be: &VulkanBackend,
    dt: infr_core::DType,
    src: &dyn Buffer,
    n: usize,
) -> Vec<f32> {
    let dst = be.alloc(n * 2, BufferUsage::Readback).unwrap();
    let rec = be.recorder().unwrap();
    rec.dequant_kv_f16(dt, src, dst.as_ref(), n);
    rec.finish().unwrap();
    let mut bytes = vec![0u8; n * 2];
    be.download(dst.as_ref(), &mut bytes).unwrap();
    bytemuck::cast_slice::<u8, u16>(&bytes)
        .iter()
        .map(|&b| half::f16::from_bits(b).to_f32())
        .collect()
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_flash_reg_matches_cpu() {
    let be = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_reg_matches_cpu") {
        return;
    }
    for &(q, kv, nh, nkv) in &[
        (128usize, 128usize, 4usize, 2usize),
        (128, 300, 2, 1),
        (200, 600, 8, 4),
        (448, 2000, 16, 8), // qwen3-shaped
        (100, 100, 2, 2),   // q<128 → padded tile
    ] {
        run_attn_flash_reg(&be, q, kv, nh, nkv, 128);
    }
    let split = be_with(|v| v.tune.pin("attn_flash.splits", "4"));
    run_attn_flash_reg(&split, 128, 2000, 16, 8, 128);
    run_attn_flash_reg(&split, 200, 600, 2, 1, 128);
}

fn run_attn_flash_reg(
    be: &VulkanBackend,
    q_len: usize,
    kv_len: usize,
    nh: usize,
    nkv: usize,
    hd: usize,
) {
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(128) * 128;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(q_len * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 128) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 128) * nkv * hd, 0.0);
    let bq = upf16(be, &qp);
    let bk = upf16(be, &kp);
    let bv = upf16(be, &vp);
    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
    let po = be
        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
        .unwrap();
    let pmb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let plb = be
        .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attention_prefill_flash_reg(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        po.as_ref(),
        pmb.as_ref(),
        plb.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        None,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; mpad * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    let err = got[..q_len * nh * hd]
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_flash_reg q_len={q_len} kv_len={kv_len} nh={nh} max_err={err:e}");
    assert!(err < 5e-3, "attn_flash_reg mismatch: {err}");
}

/// Single-split flash prefills (`n_splits == 1`) normalize directly into `attn` and skip
/// `attn_flash_combine` across `warp`, `own`, `sg`, `stage` (`attn_flash_partial`), and `reg`,
/// while `n_splits > 1` still dispatches `attn_flash_combine`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn single_split_flash_skips_combine_and_matches_cpu() {
    const NAME: &str = "single_split_flash_skips_combine_and_matches_cpu";
    let probe = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&probe, NAME) {
        return;
    }
    let (q_len, kv_len, nh, nkv, hd) = (128usize, 256usize, 4usize, 2usize, 128usize);
    let pos_offset = kv_len - q_len;
    let mpad = q_len.div_ceil(64) * 64;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    let q = r16(&synth(q_len * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);

    let mut qp = q.clone();
    qp.resize(mpad * nh * hd, 0.0);
    let mut kp = k.clone();
    kp.resize((kv_len + 128) * nkv * hd, 0.0);
    let mut vp = v.clone();
    vp.resize((kv_len + 128) * nkv * hd, 0.0);

    type Case<'a> = (&'a str, FlashStage, &'a [(&'a str, &'a str)]);
    let cases: &[Case<'_>] = &[
        (
            "warp",
            FlashStage::Off,
            &[
                ("attn_flash.warp", "true"),
                ("attn_flash.row_own", "false"),
                ("attn_flash.sg_rows", "false"),
                ("attn_flash.gqa_fold", "false"),
                ("attn_flash.coopmat2", "false"),
            ],
        ),
        (
            "own",
            FlashStage::Off,
            &[
                ("attn_flash.warp", "true"),
                ("attn_flash.row_own", "true"),
                ("attn_flash.sg_rows", "false"),
                ("attn_flash.gqa_fold", "false"),
                ("attn_flash.coopmat2", "false"),
            ],
        ),
        (
            "sg",
            FlashStage::Off,
            &[
                ("attn_flash.warp", "true"),
                ("attn_flash.row_own", "false"),
                ("attn_flash.sg_rows", "true"),
                ("attn_flash.gqa_fold", "false"),
                ("attn_flash.coopmat2", "false"),
            ],
        ),
        (
            "stage",
            FlashStage::Stage,
            &[
                ("attn_flash.warp", "false"),
                ("attn_flash.row_own", "false"),
                ("attn_flash.sg_rows", "false"),
                ("attn_flash.gqa_fold", "false"),
                ("attn_flash.coopmat2", "false"),
            ],
        ),
    ];

    let stage_fits = staged_flash_builds_fit(
        NAME,
        "attn_flash.stage",
        probe.max_shared_memory_bytes(),
        "the unstaged cases still run",
    );
    for &(label, stage, pins) in cases {
        if matches!(stage, FlashStage::Stage) && !stage_fits {
            continue;
        }
        for &(splits, expect_combine) in &[("1", false), ("2", true)] {
            let be = be_with(|t| {
                t.tune.pin("attn_flash.splits", splits);
                for &(key, val) in pins {
                    t.tune.pin(key, val);
                }
            });
            let (bq, bk, bv) = (upf16(&be, &qp), upf16(&be, &kp), upf16(&be, &vp));
            let (bytes, grids) = crate::recorder::capture_test_grids(|| {
                run_flash_bytes(
                    &be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    stage,
                    None,
                )
            });
            let has_combine = grids.iter().any(|(name, _)| *name == "attn_flash_combine");
            assert_eq!(
                has_combine, expect_combine,
                "{NAME}: {label} splits={splits} dispatched {grids:?}"
            );
            if !expect_combine {
                assert_eq!(
                    grids.len(),
                    1,
                    "{NAME}: {label} splits=1 expected single dispatch, got {grids:?}"
                );
            }
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let err = got[..q_len * nh * hd]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            assert!(
                err < 5e-3,
                "{NAME}: {label} splits={splits} max_err={err:e}"
            );
        }
    }

    for &(splits, expect_combine) in &[("1", false), ("2", true)] {
        let be = be_with(|t| {
            t.tune.pin("attn_flash.splits", splits);
        });
        let ((), grids) = crate::recorder::capture_test_grids(|| {
            run_attn_flash_reg(&be, q_len, kv_len, nh, nkv, hd);
        });
        let has_combine = grids.iter().any(|(name, _)| *name == "attn_flash_combine");
        assert_eq!(
            has_combine, expect_combine,
            "{NAME}: reg splits={splits} dispatched {grids:?}"
        );
        if !expect_combine {
            assert_eq!(
                grids.len(),
                1,
                "{NAME}: reg splits=1 expected single dispatch, got {grids:?}"
            );
        }
    }
}

/// CPU f64 reference for causal / sliding-window GQA attention with optional per-head sinks.
fn attn_hd256_ref_f64(
    qkv: (&[f32], &[f32], &[f32]),
    dims: [usize; 6],
    sinks: Option<&[f32]>,
) -> Vec<f32> {
    let (q, k, v) = qkv;
    let [q_len, nh, nkv, hd, pos_offset, window] = dims;
    let scale = 1.0f64 / (hd as f64).sqrt();
    let g = nh / nkv;
    let mut out = vec![0.0f32; q_len * nh * hd];
    for r in 0..q_len {
        let end = pos_offset + r + 1;
        let lo = if window > 0 {
            end.saturating_sub(window)
        } else {
            0
        };
        for h in 0..nh {
            let kvh = h / g;
            let qrow = &q[(r * nh + h) * hd..(r * nh + h + 1) * hd];
            let mut max_s = sinks.map_or(f64::NEG_INFINITY, |s| f64::from(s[h]));
            let mut scores = Vec::with_capacity(end - lo);
            for j in lo..end {
                let krow = &k[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += f64::from(qrow[d]) * f64::from(krow[d]);
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum = sinks.map_or(0.0f64, |s| (f64::from(s[h]) - max_s).exp());
            let mut acc = vec![0.0f64; hd];
            for (idx, &s) in scores.iter().enumerate() {
                let w = (s - max_s).exp();
                sum += w;
                let j = lo + idx;
                let vrow = &v[(j * nkv + kvh) * hd..(j * nkv + kvh + 1) * hd];
                for d in 0..hd {
                    acc[d] += w * f64::from(vrow[d]);
                }
            }
            let dst = &mut out[(r * nh + h) * hd..(r * nh + h + 1) * hd];
            for d in 0..hd {
                dst[d] = (acc[d] / sum) as f32;
            }
        }
    }
    out
}

/// GPU parity for all `hd == 256` FlashAttention paths: unfolded (`attn_flash_own_bm16_hd256` and
/// `_fa`), GQA-folded (`BM = 16, 32, 64` plain and `_fa`), `n_splits == 1` direct output vs
/// split-K combine, `sinks = Some(...)` (`n_splits == 1` and `n_splits > 1`), and in-flash KV
/// dequantization (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) held bit-identical to `dequant_kv_f16` +
/// `attn_flash_own_bm16_hd256` and within tolerance of the f64 CPU reference.
#[test]
#[ignore = "requires a Vulkan GPU with f16 cooperative matrices"]
fn hd256_flash_fold_fresh_acc_sinks_and_dequant_match_cpu() {
    use infr_core::DType;
    const NAME: &str = "hd256_flash_fold_fresh_acc_sinks_and_dequant_match_cpu";
    let probe = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&probe, NAME) {
        return;
    }
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 17 + salt * 7) % 31) as f32 - 15.0) * 0.04)
            .collect()
    };
    let hd = 256usize;
    let (nh, nkv) = (16usize, 2usize);

    // 1. Unfolded (`n_splits = 1, 2`) + GQA-folded (`BM = 16, 32, 64` multi-split and
    //    `BM = 16` single-split direct-out), across `fresh_acc = {false, true}` and
    //    `sinks = {false, true}`.
    //    (q_len, kv_len, nh, nkv, fold, pinned_splits, base_kernel)
    type Hd256Shape<'a> = (usize, usize, usize, usize, bool, Option<u32>, &'a str);
    let shapes: &[Hd256Shape<'_>] = &[
        (64, 256, 16, 2, false, Some(1), "attn_flash_own_bm16_hd256"),
        (64, 256, 16, 2, false, Some(2), "attn_flash_own_bm16_hd256"),
        // Single-split folded direct-out (`base_wg = 128 >= 96 CUs` at `bm = 16, g = 2`).
        (
            4,
            256,
            256,
            128,
            true,
            Some(1),
            "attn_flash_own_fold_bm16_hd256",
        ),
        // Multi-split folded across BM=16/32/64 (`nh=16, nkv=2, g=8`, `kv_len=2048`).
        (4, 2048, 16, 2, true, None, "attn_flash_own_fold_bm16_hd256"),
        (8, 2048, 16, 2, true, None, "attn_flash_own_fold_bm32_hd256"),
        (16, 2048, 16, 2, true, None, "attn_flash_own_fold_hd256"),
    ];
    for &(q_len, kv_len, nh, nkv, fold, pinned_splits, base_kernel) in shapes {
        if fold
            && probe.max_shared_memory_bytes() < crate::recorder::flash_fold_tile_shared_bytes(64)
            && q_len == 16
        {
            continue;
        }
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let q = r16(&synth(q_len * nh * hd, 1));
        let k = r16(&synth(kv_len * nkv * hd, 2));
        let v = r16(&synth(kv_len * nkv * hd, 3));
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize((kv_len + 128) * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize((kv_len + 128) * nkv * hd, 0.0);
        let sinks_vec: Vec<f32> = (0..nh).map(|h| -0.5 + ((h % 16) as f32) * 0.12).collect();

        for &use_sinks in &[false, true] {
            let want = attn_hd256_ref_f64(
                (&q, &k, &v),
                [q_len, nh, nkv, hd, pos_offset, 0],
                use_sinks.then_some(sinks_vec.as_slice()),
            );
            for &fresh_acc in &[false, true] {
                let be = be_with(|t| {
                    t.tune.pin("attn_flash.hd256", "true");
                    t.tune
                        .pin("attn_flash.gqa_fold", if fold { "true" } else { "false" });
                    t.tune.pin(
                        "attn_flash.fresh_acc",
                        if fresh_acc { "true" } else { "false" },
                    );
                    t.tune.pin("attn_flash.min_kv_deep", "64");
                    if let Some(splits) = pinned_splits {
                        t.tune.pin("attn_flash.splits", &splits.to_string());
                    }
                    t.tune.pin("attn_flash.fold_max_splits", "32");
                    t.tune.pin("attn_flash.fold_kv_per_split", "64");
                });
                let (bq, bk, bv) = (upf16(&be, &qp), upf16(&be, &kp), upf16(&be, &vp));
                let bsk = use_sinks.then(|| upf32(&be, &sinks_vec));
                let max_splits = if fold { 32usize } else { 8usize };
                let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                let po = be
                    .alloc(max_splits * mpad * nh * hd * 4, BufferUsage::Activations)
                    .unwrap();
                let pm = be
                    .alloc(max_splits * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let pl = be
                    .alloc(max_splits * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let ((), grids) = crate::recorder::capture_test_grids(|| {
                    let rec = be.recorder().unwrap();
                    rec.attention_prefill_flash_impl(
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        bo.as_ref(),
                        po.as_ref(),
                        pm.as_ref(),
                        pl.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos_offset,
                        FlashStage::Off,
                        None,
                        0.0,
                        bsk.as_deref(),
                        kv_len * nkv * hd,
                    );
                    rec.finish().unwrap();
                });
                let want_kernel = if fresh_acc {
                    format!("{base_kernel}_fa")
                } else {
                    base_kernel.to_string()
                };
                assert!(
                    grids.iter().any(|(name, _)| *name == want_kernel),
                    "{NAME}: q={q_len} fold={fold} fa={fresh_acc} splits={pinned_splits:?} \
                     sinks={use_sinks}: expected {want_kernel}, got {grids:?}"
                );
                let mut bytes = vec![0u8; mpad * nh * hd * 4];
                be.download(bo.as_ref(), &mut bytes).unwrap();
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let err = got[..q_len * nh * hd]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, infr_testkit::nan_max);
                assert!(
                    err < 5e-3,
                    "{NAME}: {want_kernel} splits={pinned_splits:?} sinks={use_sinks} \
                     max_err={err:e}"
                );
            }
        }
    }

    // 2. In-flash KV dequantization at hd=256 (Q4_0, Q4_1, Q5_0, Q5_1): bit-identical to
    //    `dequant_kv_f16` + `attn_flash_own_bm16_hd256`.
    let (q_len, kv_len) = (64usize, 192usize);
    let pos_offset = kv_len - q_len;
    let q = r16(&synth(q_len * nh * hd, 9));
    let be = be_with(|t| {
        t.tune.pin("attn_flash.hd256", "true");
        t.tune.pin("attn_flash.gqa_fold", "false");
        t.tune.pin("attn_flash.splits", "2");
    });
    let bq = upf16(&be, &q);
    for dt in [DType::Q4_0, DType::Q4_1, DType::Q5_0, DType::Q5_1] {
        let ne = (kv_len + 64) * nkv * hd;
        let kb_bytes = quant_rows(dt, ne, 3);
        let vb_bytes = quant_rows(dt, ne, 5);
        let bk_q = be.alloc(kb_bytes.len(), BufferUsage::KvCache).unwrap();
        let bv_q = be.alloc(vb_bytes.len(), BufferUsage::KvCache).unwrap();
        be.upload(bk_q.as_ref(), &kb_bytes).unwrap();
        be.upload(bv_q.as_ref(), &vb_bytes).unwrap();
        let bk_f16 = be.alloc(ne * 2, BufferUsage::Activations).unwrap();
        let bv_f16 = be.alloc(ne * 2, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.dequant_kv_f16(dt, bk_q.as_ref(), bk_f16.as_ref(), ne);
        rec.dequant_kv_f16(dt, bv_q.as_ref(), bv_f16.as_ref(), ne);
        rec.finish().unwrap();

        let ref_bytes = run_flash_bytes(
            &be,
            bq.as_ref(),
            bk_f16.as_ref(),
            bv_f16.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Off,
            None,
        );
        let (deq_bytes, grids) = crate::recorder::capture_test_grids(|| {
            run_flash_bytes(
                &be,
                bq.as_ref(),
                bk_q.as_ref(),
                bv_q.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Dequant(dt),
                None,
            )
        });
        let want_deq = crate::kernels::attn_flash_own_hd256_deq_spv(dt).unwrap().0;
        assert!(
            grids.iter().any(|(name, _)| *name == want_deq),
            "{NAME}: {dt:?} expected {want_deq}, got {grids:?}"
        );
        let n_bytes = q_len * nh * hd * 4;
        assert_eq!(
            &deq_bytes[..n_bytes],
            &ref_bytes[..n_bytes],
            "{NAME}: {dt:?} in-flash dequant must be bit-identical to prepass + direct"
        );
    }
}

/// GPU parity for `attn_partial_mrows_c256_hd256` across `GQA_G = 1, 2, 4`, bound & BDA,
/// causal & sliding window, and optional `sinks`: matches f64 CPU reference and is bit-identical
/// across `GQA_G`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn hd256_attn_partial_mrows_matches_cpu() {
    const NAME: &str = "hd256_attn_partial_mrows_matches_cpu";
    let (rows, kv_len, nh, nkv, hd, chunk) = (8usize, 600usize, 8usize, 2usize, 256usize, 256usize);
    let n_chunks = kv_len.div_ceil(chunk);
    let pos = kv_len - rows;
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 19 + salt * 11) % 29) as f32 - 14.0) * 0.04)
            .collect()
    };
    let q = r16(&synth(rows * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let sinks_vec: Vec<f32> = (0..nh).map(|h| -0.4 + (h as f32) * 0.15).collect();

    for &window in &[0usize, 128usize] {
        for &use_sinks in &[false, true] {
            let want = attn_hd256_ref_f64(
                (&q, &k, &v),
                [rows, nh, nkv, hd, pos, window],
                use_sinks.then_some(sinks_vec.as_slice()),
            );
            let mut ref_g1: Option<Vec<u8>> = None;
            for gqa in [1usize, 2, 4] {
                let be = be_with(|t| {
                    t.tune.pin("attn_mrows.mode", "force");
                    t.tune.pin("attn_mrows.gqa_heads", &gqa.to_string());
                    t.tune.pin("attn_mrows.subgroup", "32");
                });
                let taken = crate::kernels::attn_mrows_gqa_heads(
                    gqa,
                    nh,
                    nkv,
                    be.max_shared_memory_bytes(),
                    32,
                    hd,
                );
                if taken != gqa {
                    continue;
                }
                for bda in [false, true] {
                    let bq = upf16(&be, &q);
                    let usage = if bda {
                        BufferUsage::KvCache
                    } else {
                        BufferUsage::Activations
                    };
                    let bk = be.alloc(k.len() * 2, usage).unwrap();
                    let bv = be.alloc(v.len() * 2, usage).unwrap();
                    be.upload(bk.as_ref(), &infr_testkit::f16_bytes(&k))
                        .unwrap();
                    be.upload(bv.as_ref(), &infr_testkit::f16_bytes(&v))
                        .unwrap();
                    let kv_addr = if bda {
                        bk.device_addr().zip(bv.device_addr())
                    } else {
                        None
                    };
                    let bsk = use_sinks.then(|| upf32(&be, &sinks_vec));
                    let bo = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
                    let pm = be
                        .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                        .unwrap();
                    let pl = be
                        .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                        .unwrap();
                    let pacc = be
                        .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
                        .unwrap();
                    let ((), grids) = crate::recorder::capture_test_grids(|| {
                        let rec = be.recorder().unwrap();
                        rec.attn_kv_split_impl(
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            bo.as_ref(),
                            pm.as_ref(),
                            pl.as_ref(),
                            pacc.as_ref(),
                            rows,
                            pos,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            n_chunks,
                            0.0,
                            window,
                            None,
                            false,
                            false,
                            0,
                            true,
                            kv_addr,
                            None,
                            None,
                            bsk.as_deref(),
                        );
                        rec.finish().unwrap();
                    });
                    let want_k = crate::kernels::attn_mrows_kernel(gqa, kv_addr.is_some(), 32, hd)
                        .unwrap()
                        .0;
                    assert!(
                        grids.iter().any(|(name, _)| *name == want_k),
                        "{NAME}: gqa={gqa} bda={bda} expected {want_k}, got {grids:?}"
                    );
                    let mut bytes = vec![0u8; rows * nh * hd * 4];
                    be.download(bo.as_ref(), &mut bytes).unwrap();
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let err = got
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0f32, infr_testkit::nan_max);
                    assert!(
                        err < 2e-3,
                        "{NAME}: {want_k} window={window} sinks={use_sinks} max_err={err:e}"
                    );
                    if let Some(prev) = &ref_g1 {
                        assert_eq!(
                            &bytes, prev,
                            "{NAME}: {want_k} window={window} sinks={use_sinks} differs from g1"
                        );
                    } else {
                        ref_g1 = Some(bytes);
                    }
                }
            }
        }
    }
}

/// Planar `Q8_0` and `IQ4_NL` in-flash prefill dequantization across `attn_flash_warp_deq_*`
/// (`hd=128`), `attn_flash_partial_deq_*` (`hd=128`, `warp=false`), and
/// `attn_flash_own_bm16_hd256_deq_*` (`hd=256`) match the `dequant_q8_f16` / `dequant_kv_iq4_nl`
/// prepass + direct flash path bit-for-bit, including when planar `Q8_0` cache capacity exceeds
/// `kv_len`.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_q8_planar_and_iq4_nl_dequant_parity() {
    use infr_core::DType;
    let be_warp = be_with(|v| v.tune.pin("attn_flash.splits", "2"));
    if !crate::test_has_f16_coopmat(&be_warp, "attn_flash_q8_planar_and_iq4_nl_dequant_parity") {
        return;
    }
    if !staged_flash_builds_fit(
        "attn_flash_q8_planar_and_iq4_nl_dequant_parity",
        "attn_flash.dequant",
        be_warp.max_shared_memory_bytes(),
        "nothing left to run",
    ) {
        return;
    }
    let be_partial = be_with(|v| {
        v.tune.pin("attn_flash.splits", "2");
        v.tune.pin("attn_flash.warp", "false");
    });
    let make_vals = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };

    for &(hd, use_partial) in &[(128usize, false), (128usize, true), (256usize, false)] {
        let be = if use_partial { &be_partial } else { &be_warp };
        let q_len = 64usize;
        let kv_len = 256usize;
        let cap_rows = kv_len + 128; // cap > kv_len tests planar Q8 scale-region indexing
        let nh = 8usize;
        let nkv = 2usize;
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let ne = kv_len * nkv * hd;
        let cap = cap_rows * nkv * hd;
        let max_splits = 2usize;

        let bq = {
            let mut v = r16(&make_vals(q_len * nh * hd, 11));
            v.resize(mpad * nh * hd, 0.0);
            upf16(be, &v)
        };
        let upf32 = |be: &VulkanBackend, v: &[f32]| -> Box<dyn Buffer> {
            let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let bk_f32 = upf32(be, &make_vals(ne, 23));
        let bv_f32 = upf32(be, &make_vals(ne, 37));

        for dt in [DType::Q8_0, DType::Iq4Nl] {
            let blk_bytes = if dt == DType::Q8_0 { 34usize } else { 18usize };
            let cache_bytes = (cap / 32) * blk_bytes;
            let bkq = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
            let bvq = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
            let ksc = be
                .alloc((kv_len + 64) * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            let vsc = be
                .alloc((kv_len + 64) * nkv * hd * 2, BufferUsage::Activations)
                .unwrap();
            {
                let rec = be.recorder().unwrap();
                if dt == DType::Q8_0 {
                    rec.store_q8(bk_f32.as_ref(), bkq.as_ref(), ne, 0, cap, false, 0);
                    rec.store_q8(bv_f32.as_ref(), bvq.as_ref(), ne, 0, cap, false, 0);
                    rec.dequant_q8_f16(bkq.as_ref(), ksc.as_ref(), ne, cap);
                    rec.dequant_q8_f16(bvq.as_ref(), vsc.as_ref(), ne, cap);
                } else {
                    rec.quant_kv(dt, bk_f32.as_ref(), bkq.as_ref(), ne, 0, false);
                    rec.quant_kv(dt, bv_f32.as_ref(), bvq.as_ref(), ne, 0, false);
                    rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                    rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                }
                rec.finish().unwrap();
            }

            let run = |kc: &dyn Buffer, vc: &dyn Buffer, stage: FlashStage| -> Vec<u8> {
                let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                let po = be
                    .alloc(max_splits * mpad * nh * hd * 4, BufferUsage::Activations)
                    .unwrap();
                let pm = be
                    .alloc(max_splits * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let pl = be
                    .alloc(max_splits * mpad * nh * 4, BufferUsage::Activations)
                    .unwrap();
                let rec = be.recorder().unwrap();
                rec.attention_prefill_flash_impl(
                    bq.as_ref(),
                    kc,
                    vc,
                    bo.as_ref(),
                    po.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    stage,
                    None,
                    0.0,
                    None,
                    cap,
                );
                rec.finish().unwrap();
                let mut out = vec![0u8; q_len * nh * hd * 4];
                be.download(bo.as_ref(), &mut out).unwrap();
                out
            };

            let ref_bytes = run(ksc.as_ref(), vsc.as_ref(), FlashStage::Off);
            let deq_bytes = run(bkq.as_ref(), bvq.as_ref(), FlashStage::Dequant(dt));
            let rf: &[f32] = bytemuck::cast_slice(&ref_bytes);
            assert!(
                rf.iter().any(|x| x.is_finite() && *x != 0.0),
                "hd={hd} partial={use_partial} {dt:?}: degenerate reference output"
            );
            assert_eq!(
                deq_bytes, ref_bytes,
                "hd={hd} partial={use_partial} {dt:?}: in-flash dequant must be bit-identical to prepass"
            );
        }
    }
}
