#![cfg(not(target_os = "macos"))]
//! GPU bit-identity parity for fused decode `attn_combine_q8` (static split-K) and
//! `attn_combine_live_q8` (record-once replay) against separate `attn_combine` /
//! `attn_combine_live` + `quant_q8` dispatches across `hd = 64, 128` and multiple `nh`.

use infr_core::backend::{Backend, BufferUsage};
use infr_vulkan::VulkanBackend;

/// Deterministic f16 buffer drawn from `[-1.5, 1.5)`. When `zero_first_block` is true, elements
/// with `(idx % (nkv * hd)) < 32` are zeroed so the first 32-element Q8 block of head 0 exercises
/// the `amax == 0.0` branch.
fn make_f16_bytes(n: usize, seed: u64, stride: usize, zero_first_block: bool) -> Vec<u8> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15 ^ seed;
    let mut next_u32 = || -> u32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v = if zero_first_block && (i % stride) < 32 {
            0.0f32
        } else {
            let u = (next_u32() as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            (u * 1.5) as f32
        };
        out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn check_shape(be: &VulkanBackend, nh: usize, nkv: usize, hd: usize, kv_len: usize, chunk: usize) {
    let rows = 1usize;
    let pos = kv_len - 1;
    let n_chunks = kv_len.div_ceil(chunk);
    let out_elems = nh * hd;
    let nblk = out_elems / 32;
    let cache_elems = kv_len * nkv * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let window = 0usize;
    let cap = 0usize;

    let q_bytes = make_f16_bytes(out_elems, 0x101 ^ (nh as u64), hd, false);
    let k_bytes = make_f16_bytes(cache_elems, 0x202 ^ (hd as u64), nkv * hd, false);
    let v_bytes = make_f16_bytes(cache_elems, 0x303 ^ (kv_len as u64), nkv * hd, true);

    let qb = be.alloc(out_elems * 2, BufferUsage::Activations).unwrap();
    let kb = be.alloc(cache_elems * 2, BufferUsage::Activations).unwrap();
    let vb = be.alloc(cache_elems * 2, BufferUsage::Activations).unwrap();
    be.upload(qb.as_ref(), &q_bytes).unwrap();
    be.upload(kb.as_ref(), &k_bytes).unwrap();
    be.upload(vb.as_ref(), &v_bytes).unwrap();

    let pm = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pl = be
        .alloc(nh * n_chunks * 4, BufferUsage::Activations)
        .unwrap();
    let pacc = be
        .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
        .unwrap();

    // ── Static split-K (`attn_combine` + `quant_q8` vs `attn_combine_q8`) ───────────────────
    let o_ref = be.alloc(out_elems * 4, BufferUsage::Activations).unwrap();
    let qa_ref = be.alloc(out_elems, BufferUsage::Activations).unwrap();
    let d_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_ref = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let o_got = be.alloc(out_elems * 4, BufferUsage::Activations).unwrap();
    let qa_got = be.alloc(out_elems, BufferUsage::Activations).unwrap();
    let d_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();
    let s_got = be.alloc(nblk * 2, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.attn_kv_split(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        o_ref.as_ref(),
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
        scale,
        window,
        None,
        false,
        false,
        cap,
        false,
    );
    rec.quant_q8(
        o_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        out_elems,
    );
    rec.attn_kv_split_q8(
        qb.as_ref(),
        kb.as_ref(),
        vb.as_ref(),
        o_got.as_ref(),
        qa_got.as_ref(),
        d_got.as_ref(),
        s_got.as_ref(),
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
        scale,
        window,
        None,
        false,
        false,
        cap,
        false,
    );
    rec.finish().unwrap();

    let mut o_ref_b = vec![0u8; out_elems * 4];
    let mut o_got_b = vec![0u8; out_elems * 4];
    let mut qa_ref_b = vec![0u8; out_elems];
    let mut qa_got_b = vec![0u8; out_elems];
    let mut d_ref_b = vec![0u8; nblk * 2];
    let mut d_got_b = vec![0u8; nblk * 2];
    let mut s_ref_b = vec![0u8; nblk * 2];
    let mut s_got_b = vec![0u8; nblk * 2];

    be.download(o_ref.as_ref(), &mut o_ref_b).unwrap();
    be.download(o_got.as_ref(), &mut o_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    assert_eq!(
        o_got_b, o_ref_b,
        "attn_combine_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: o bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "attn_combine_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "attn_combine_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "attn_combine_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: sact bits differ"
    );

    // ── Record-once replay (`attn_combine_live` + `quant_q8` vs `attn_combine_live_q8`) ─────
    let params = be.alloc(8, BufferUsage::Activations).unwrap();
    be.upload(
        params.as_ref(),
        bytemuck::cast_slice(&[pos as u32, kv_len as u32]),
    )
    .unwrap();
    let args = be.alloc(16, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, window, false, false);
    rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, window);
    // SAFETY: the prologue above wrote `args` for this call, `kv_len <= n_chunks * chunk`, and
    // `finish` waits while every buffer stays alive.
    unsafe {
        rec.attn_kv_split_dynac(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            o_ref.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            args.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            false,
            cap,
        );
    }
    rec.quant_q8(
        o_ref.as_ref(),
        qa_ref.as_ref(),
        d_ref.as_ref(),
        s_ref.as_ref(),
        rows,
        out_elems,
    );
    // SAFETY: same prologue `args` and buffer lifetimes as above.
    unsafe {
        rec.attn_kv_split_dynac_q8(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            o_got.as_ref(),
            qa_got.as_ref(),
            d_got.as_ref(),
            s_got.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            args.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            false,
            cap,
        );
    }
    rec.finish().unwrap();

    be.download(o_ref.as_ref(), &mut o_ref_b).unwrap();
    be.download(o_got.as_ref(), &mut o_got_b).unwrap();
    be.download(qa_ref.as_ref(), &mut qa_ref_b).unwrap();
    be.download(qa_got.as_ref(), &mut qa_got_b).unwrap();
    be.download(d_ref.as_ref(), &mut d_ref_b).unwrap();
    be.download(d_got.as_ref(), &mut d_got_b).unwrap();
    be.download(s_ref.as_ref(), &mut s_ref_b).unwrap();
    be.download(s_got.as_ref(), &mut s_got_b).unwrap();

    assert_eq!(
        o_got_b, o_ref_b,
        "attn_combine_live_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: o bits differ"
    );
    assert_eq!(
        qa_got_b, qa_ref_b,
        "attn_combine_live_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: qa bits differ"
    );
    assert_eq!(
        d_got_b, d_ref_b,
        "attn_combine_live_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: dact bits differ"
    );
    assert_eq!(
        s_got_b, s_ref_b,
        "attn_combine_live_q8 nh={nh} nkv={nkv} hd={hd} kv_len={kv_len}: sact bits differ"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_combine_q8_matches_separate_combine_and_quant_q8_bit_for_bit() {
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new()) else {
        infr_testkit::note_skip(&"no Vulkan device");
        return;
    };
    for &(nh, nkv, hd, kv_len, chunk) in &[
        (4usize, 2usize, 64usize, 192usize, 64usize),
        (8, 2, 64, 300, 64),
        (4, 2, 128, 192, 64),
        (16, 4, 128, 512, 64),
    ] {
        check_shape(&be, nh, nkv, hd, kv_len, chunk);
    }
    eprintln!(
        "attn_combine_q8 / attn_combine_live_q8 bit-identical to separate combine + quant_q8 \
         across hd=64,128 and multiple nh"
    );
}
