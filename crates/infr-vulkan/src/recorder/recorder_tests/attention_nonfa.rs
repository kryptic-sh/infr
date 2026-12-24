//! The non-fused prefill attention.

use super::*;

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nonfa_matches_cpu() {
    let be = be_with(|_| {});
    if !crate::test_has_f16_coopmat(&be, "attention_prefill_nonfa_matches_cpu") {
        return;
    }
    let split = be_with(|v| v.tune.pin("attn_pv.splits", "4"));
    // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes, whose
    // bound is the same.
    for f16 in [false, true] {
        // hd=128 (qwen3), full causal, default scale — the pre-existing regression cases.
        run_attn_prefill_nonfa(&be, 64, 64, 2, 1, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 128, 200, 4, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 70, 70, 2, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 192, 500, 2, 1, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&be, 80, 300, 9, 3, 64, 0, 0.0, f16);
        // gemma: hd=256 (SWA, GQA 16:8) and hd=512 (full, GQA 16:1), with the sliding-window
        // mask and the scale override (gemma4 = 1.0). These are the paths the new routing
        // exercises.
        // gemma4 SWA, gemma4 full, gemma3 SWA, then SWA with non-64-aligned q.
        run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 1.0, f16);
        run_attn_prefill_nonfa(&be, 128, 300, 16, 1, 512, 0, 1.0, f16);
        run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 0.0, f16);
        run_attn_prefill_nonfa(&be, 70, 400, 16, 8, 256, 64, 1.0, f16);
        // Force the split-K PV path (n_splits>1) and verify the partial-sum reduce is correct,
        // incl. with a window (split reduce must respect the softmax mask) and hd=512.
        run_attn_prefill_nonfa(&split, 70, 300, 4, 2, 128, 0, 0.0, f16);
        run_attn_prefill_nonfa(&split, 128, 500, 2, 1, 128, 0, 0.0, f16);
        // SWA, long kv, then hd=512, long kv.
        run_attn_prefill_nonfa(&split, 128, 3000, 16, 8, 256, 200, 1.0, f16);
        run_attn_prefill_nonfa(&split, 128, 3000, 16, 1, 512, 0, 1.0, f16);
    }
}

/// The non-FA coopmat prefill (`attn_qk` → `attn_softmax` → `attn_pv{,_warp}`) gives a
/// non-finite V at a masked key no weight wherever the key is masked for all 64 rows of an
/// `attn_pv` workgroup's tile: at or past `kv_len` (the P·V reads up to `kv_len` rounded to
/// 256, and a rewind leaves stale rows there), past the causal end of every row of the tile,
/// or below the window base of every row. Planted: `+inf` and NaN rows of V inside `kv_len`
/// (past some rows' causal end, below some rows' window base) and non-finite K and V rows
/// past it. Every row whose reference is finite and whose whole 64-row tile has the planted
/// keys masked must match the host reference; a key masked for some rows of a tile and live
/// for others still multiplies its V by P = 0 (docs/backlog/masked-v-nan-left.md). Runs
/// `attn_pv` and `attn_pv_warp`, unsplit and split-K, and checks which kernel ran.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_prefill_nonfa_masked_nonfinite_v() {
    const NAME: &str = "attention_prefill_nonfa_masked_nonfinite_v";
    let be = |splits: &str, warp: bool| {
        be_with(|v| {
            v.tune.pin("attn_pv.splits", splits);
            v.tune
                .pin("attn_nonfa.pv_warp", if warp { "true" } else { "false" });
        })
    };
    if !crate::test_has_f16_coopmat(&be("1", true), NAME) {
        return;
    }
    // (kernel that must run, backend, head dim)
    let cases: Vec<(&str, VulkanBackend, usize)> = vec![
        ("attn_pv", be("1", false), 128),
        ("attn_pv", be("3", false), 64),
        ("attn_pv_warp", be("1", true), 256),
        ("attn_pv_warp", be("3", true), 128),
    ];
    for (kernel, be, hd) in &cases {
        let hd = *hd;
        // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes.
        for f16_scores in [false, true] {
            let score_size = if f16_scores { 2 } else { 4 };
            // (q_len, kv_len, nh, nkv, window)
            for &(q_len, kv_len, nh, nkv, window) in &[
                (100usize, 300usize, 4usize, 2usize, 0usize),
                (192, 500, 2, 1, 0),
                (130, 700, 4, 2, 100),
            ] {
                let pos = kv_len - q_len;
                let rw = nkv * hd;
                let mpad = q_len.div_ceil(64) * 64;
                let kv_pad = kv_len.div_ceil(256) * 256;
                let rows = kv_pad + 64;
                let lo = |r: usize| {
                    if window > 0 {
                        (pos + r + 1).saturating_sub(window)
                    } else {
                        0
                    }
                };
                let masked = |r: usize, p: usize| p > pos + r || p < lo(r);
                let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let bq = upf16(be, &qp);
                // Inside kv_len: past the causal end of the first tile's rows, or (windowed)
                // below the window base of the second tile's rows. One kind at a time, so the
                // rows one poisons do not hide the rows the other is masked for.
                let mut kinds = vec![(pos + 70, f32::INFINITY)];
                if window > 0 {
                    kinds.push((pos + 64 - window - 5, f32::NAN));
                }
                for (planted, inside, stale) in kinds
                    .iter()
                    .flat_map(|&kind| [(Some(kind), false), (Some(kind), true)])
                    .chain([(None, true)])
                    .map(|(kind, stale)| (kind, kind.is_some(), stale))
                {
                    let mut kc = k.clone();
                    let mut vc = v.clone();
                    if let Some((p, x)) = planted {
                        plant_row(&mut vc, rw, p, x);
                    }
                    let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, window, 0.0);
                    kc.resize(rows * rw, 0.0);
                    vc.resize(rows * rw, 0.0);
                    if stale {
                        for j in kv_len..rows {
                            let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                            plant_row(&mut kc, rw, j, x);
                            plant_row(&mut vc, rw, j, x);
                        }
                    }
                    let bk = upf16(be, &kc);
                    let bv = upf16(be, &vc);
                    let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                    let bs = be
                        .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
                        .unwrap();
                    let bpv = be
                        .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
                        .unwrap();
                    let rec = be.recorder().unwrap();
                    let ((), grids) = crate::recorder::capture_test_grids(|| {
                        rec.attention_prefill_nonfa(
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            bo.as_ref(),
                            bs.as_ref(),
                            bpv.as_ref(),
                            q_len,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            window,
                            0.0,
                            f16_scores,
                        )
                    });
                    assert_nonfa_score_kernels(be, &grids, f16_scores, kernel);
                    rec.finish().unwrap();
                    let mut bytes = vec![0u8; mpad * nh * hd * 4];
                    be.download(bo.as_ref(), &mut bytes).unwrap();
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let label = format!(
                        "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} win={window} \
                     inside={inside} stale={stale} f16_scores={f16_scores}"
                    );
                    // A planted key must be masked for every row of the row's 64-row tile.
                    let skip = |row: usize| {
                        let t0 = row / 64 * 64;
                        planted.is_some_and(|(p, _)| (t0..t0 + 64).any(|r| !masked(r, p)))
                    };
                    let (compared, poisoned) = finite_rows_match(
                        &label,
                        &got[..q_len * nh * hd],
                        &want,
                        hd,
                        nh,
                        5e-3,
                        skip,
                    );
                    println!("{label}: {compared} slices match, {poisoned} poisoned");
                    assert!(compared > 0, "{label}: no row compared");
                    assert_eq!(poisoned > 0, inside, "{label}: planting");
                }
            }
        }
        let built = be.shared.kernels.lock().unwrap().contains_key(kernel);
        assert!(built, "{kernel} never ran");
    }
}

/// `attn_flash.warp`, `attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` pick the warp builds by
/// default, and turning the tuning parameter off takes the 4-warp / non-warp build.
#[test]
fn attention_warp_builds_follow_tuning() {
    use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
    let def = fixture_tuning("unknown");
    assert!(flash_warp_on(&def));
    assert!(nonfa_qk_warp(&def));
    assert!(nonfa_pv_warp(&def, 128));
    assert!(nonfa_pv_warp(&def, 256));
    assert!(!nonfa_pv_warp(&def, 64), "hd 64 has no attn_pv_warp tile");

    let off = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.warp=false,attn_nonfa.qk_warp=false,attn_nonfa.pv_warp=false",
        )],
    );
    assert!(!flash_warp_on(&off));
    assert!(!nonfa_qk_warp(&off));
    assert!(!nonfa_pv_warp(&off, 128));
}
