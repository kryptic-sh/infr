//! Single-pass decode attention.

use super::*;

/// `Recorder::attention` against the per-kernel harness's reference for `attn.comp`
/// (`kernel_precision::attention::check_online_attention`) at a ragged last workgroup and,
/// with the split point lowered, through `dispatch_wide`'s 2-D split with a padding workgroup.
/// The output starts NaN, so a (token, head) pair the grid leaves out fails the bound; the
/// recorded grid is pinned to one thread per pair in `ATTENTION_WG`-wide workgroups, so a grid
/// too large fails too.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attention_recorder_matches_host() {
    use crate::kernel_precision::attention::check_online_attention;
    const HD: usize = 16;
    const NKV: usize = 4;
    let be = be_with(|_| {});
    // (tokens, heads, split point): 156 pairs in three workgroups, the last ragged; then 660
    // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
    for (t, nh, split) in [(13usize, 12usize, None), (5, 132, Some(3u32))] {
        let q: Vec<f32> = (0..t * nh * HD).map(|i| (i as f32 * 0.013).sin()).collect();
        let k: Vec<f32> = (0..t * NKV * HD)
            .map(|i| (i as f32 * 0.017).cos())
            .collect();
        let v: Vec<f32> = (0..t * NKV * HD)
            .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
            .collect();
        let (qb, kb, vb) = (upf32(&be, &q), upf32(&be, &k), upf32(&be, &v));
        let o = nan_buffer(&be, t * nh * HD * 4, BufferUsage::Activations);
        let (n_split, grids) = record_counting_grids(&be, split, |r| {
            r.attention(
                qb.as_ref(),
                kb.as_ref(),
                vb.as_ref(),
                o.as_ref(),
                t,
                nh,
                NKV,
                HD,
            )
        });
        assert_eq!(n_split > 0, split.is_some(), "{t}x{nh}: split taken");
        let got = download_f32(&be, o.as_ref(), t * nh * HD);
        check_online_attention(&q, &k, &v, (t, nh, NKV, HD), &got)
            .unwrap_or_else(|why| panic!("{t}x{nh}: {why}"));
        let groups = (t * nh).div_ceil(ATTENTION_WG) as u32;
        assert_eq!(grids, [("attention", wide_grid(groups, split))], "{t}x{nh}");
    }
}

fn run_attn_kv(q_len: usize, kv_len: usize, nh: usize, nkv: usize, hd: usize) {
    let be = VulkanBackend::new().unwrap();
    let pos_offset = kv_len - q_len; // new tokens are the last q_len of the cache
    let synth = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
            .collect()
    };
    // q/k/v are f16 on the GPU; round the reference inputs to f16 too so the test isolates the
    // attention math (not f16 rounding).
    let q = r16(&synth(q_len * nh * hd, 1));
    let k = r16(&synth(kv_len * nkv * hd, 2));
    let v = r16(&synth(kv_len * nkv * hd, 3));
    let bq = upf16(&be, &q);
    let bk = upf16(&be, &k);
    let bv = upf16(&be, &v);
    let bo = be
        .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
        .unwrap();
    let rec = be.recorder().unwrap();
    rec.attn_kv(
        bq.as_ref(),
        bk.as_ref(),
        bv.as_ref(),
        bo.as_ref(),
        q_len,
        kv_len,
        nh,
        nkv,
        hd,
        pos_offset,
        0,     // full causal (no sliding window)
        0.0,   // default 1/√hd scale
        false, // k f16
        false, // v f16
        0,     // cap (unused for f16)
    );
    rec.finish().unwrap();
    let mut bytes = vec![0u8; q_len * nh * hd * 4];
    be.download(bo.as_ref(), &mut bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&bytes);
    let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
    let err = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, infr_testkit::nan_max);
    println!("attn_kv q_len={q_len} kv_len={kv_len} max_err={err:e}");
    assert!(err < 5e-3, "attn_kv mismatch: {err}");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_decode_matches_cpu() {
    // decode: 1 new token over a cache; 2500 exercises multi-tile flash (>TILE=1024)
    run_attn_kv(1, 200, 9, 3, 64);
    run_attn_kv(1, 13, 4, 2, 32);
    run_attn_kv(1, 1, 4, 2, 32);
    run_attn_kv(1, 2500, 9, 3, 64);
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_kv_prefill_matches_cpu() {
    run_attn_kv(17, 17, 9, 3, 64);
    run_attn_kv(40, 1500, 9, 3, 64); // multi-tile prefill (kv_len > TILE)
    // gemma4: SWA layers (hd=256, GQA 16:8) and full layers (hd=512, GQA 16:1).
    run_attn_kv(17, 17, 16, 8, 256);
    run_attn_kv(17, 17, 16, 1, 512);
    run_attn_kv(1, 200, 16, 1, 512); // gemma4 full-layer decode
}

/// `attn_temp` refuses an element count past its shader's `uint` index by name, before it
/// records anything, rather than truncating the count.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_temp_refuses_an_element_count_past_u32() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let rows = (u32::MAX as usize).div_ceil(64) + 1;
    let err = rec
        .attn_temp(dummy.as_ref(), dummy.as_ref(), None, rows, 64, 0, 8, 0.1, 0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("exceed attn_temp.comp's u32 element index"),
        "expected the element-count refusal, got {err}"
    );
    rec.finish().unwrap();
}

/// `ssmax` refuses an element count past its shader's `uint` index by name, before it records
/// anything, rather than truncating the count.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn ssmax_refuses_an_element_count_past_u32() {
    let be = be_with(|_| {});
    let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    let rows = (u32::MAX as usize).div_ceil(64) + 1;
    let err = rec
        .ssmax(
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            dummy.as_ref(),
            None,
            rows,
            1,
            64,
            0,
        )
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("exceed ssmax.comp's u32 element index"),
        "expected the element-count refusal, got {err}"
    );
    rec.finish().unwrap();
}
