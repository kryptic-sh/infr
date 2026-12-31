//! Record-once `_dyn` decode-replay parity tests for the extended replay surface:
//! `WriteKv` (`Q4_1`/`Q5_0`/`Q5_1`/`Bf16`/`F32` and strided/biased), `Penalties`, `AttnTemp`,
//! `Ssmax`, `Mla`, `TopkMask`, `LightningIndexer`, `LightningIndexerCand`, `MsaIndexer`,
//! `MsaAttention`, `IndexPool`, `IndexPoolSelect`, strided `QkNorm`/`Rope`/`DeltaNet`, and
//! `Softmax { scale_buf }`.

use super::*;
use infr_core::budget::kv_fmt_bytes;

/// Helper: build a minimal anchor `Rope` + `Mla` (so replay works on any device without needing
/// 1024-thread `attnvec_dyn_*` threadgroups) or `MsaAttention` when testing auxiliary ops in
/// record-once replay.
struct MlaAnchor {
    rope_x: TensorId,
    positions: TensorId,
    q: TensorId,
    k_cache: TensorId,
    wk_b: TensorId,
    wv_b: TensorId,
    dst: TensorId,
}

fn push_mla_anchor(g: &mut Graph, cache_rows: usize, pos: u32) -> MlaAnchor {
    let hd = 16usize;
    let lora = 16usize;
    let rope_d = 8usize;
    let key_len = lora + rope_d;
    let rope_x = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let roped = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
    g.push(Op::Rope {
        x: rope_x,
        positions,
        dst: roped,
        rows: 1,
        n_head: 1,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e4,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
        x_off: 0,
        bias: None,
    });
    let q = g.input(TensorDesc::new(vec![1, 2, lora + rope_d], DType::F32));
    let k_cache = g.input(TensorDesc::new(vec![cache_rows, key_len], DType::F16));
    let wk_b = g.weight(TensorDesc::new(vec![2, lora, lora], DType::F32));
    let wv_b = g.weight(TensorDesc::new(vec![2, hd, lora], DType::F32));
    let dst = g.output(TensorDesc::new(vec![1, 2, hd], DType::F32));
    g.push(Op::Mla {
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
        rows: 1,
        kv_len: pos + 1,
        n_head: 2,
        q_head_dim: (lora + rope_d) as u32,
        kv_lora_rank: lora as u32,
        qk_nope_dim: lora as u32,
        qk_rope_dim: rope_d as u32,
        v_head_dim: hd as u32,
        scale: 1.0 / (key_len as f32).sqrt(),
        mask: AttnMask::Causal,
        pos,
        theta: 1e4,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    });
    MlaAnchor {
        rope_x,
        positions,
        q,
        k_cache,
        wk_b,
        wv_b,
        dst,
    }
}

fn anchor_inputs(
    a: &MlaAnchor,
    cache_rows: usize,
    pos: i32,
    seed: u64,
) -> Vec<(TensorId, Vec<u8>)> {
    let hd = 16usize;
    let lora = 16usize;
    let rope_d = 8usize;
    let key_len = lora + rope_d;
    let k_f16: Vec<u16> = rand_f32(cache_rows * key_len, seed + 2)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    vec![
        (a.positions, i32_bytes(&[pos])),
        (a.rope_x, f32_bytes(&rand_f32(hd, seed))),
        (a.q, f32_bytes(&rand_f32(2 * key_len, seed + 1))),
        (a.k_cache, bytemuck::cast_slice(&k_f16).to_vec()),
        (a.wk_b, f32_bytes(&rand_f32(2 * lora * lora, seed + 3))),
        (a.wv_b, f32_bytes(&rand_f32(2 * hd * lora, seed + 4))),
    ]
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    bytemuck::cast_slice(v).to_vec()
}

fn writekv_dyn_format_replays_at_live_position(dtype: DType, expected_kernel: &'static str) {
    let be = MetalBackend::new().expect("metal backend");
    let cache_rows = 16usize;
    let rs = 64usize;
    let byte_len = kv_fmt_bytes(dtype, cache_rows * rs);

    let build = |pos: u32| {
        let mut g = Graph::new();
        let a = push_mla_anchor(&mut g, cache_rows, pos);
        let src = g.input(TensorDesc::new(vec![1, rs], DType::F32));
        let cache = g.input(TensorDesc::new(vec![cache_rows, rs], dtype));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: rs as u32,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        (g, a, src, cache)
    };

    let (g_rec, a_rec, src_id, cache_id) = build(2);
    let src0 = rand_f32(rs, 100);
    let src1 = rand_f32(rs, 200);
    let mut bound = anchor_inputs(&a_rec, cache_rows, 2, 10);
    bound.push((src_id, f32_bytes(&src0)));
    bound.push((cache_id, vec![0u8; byte_len]));

    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in &bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    let out_buf = be.alloc(2 * 16 * 4, BufferUsage::Activations).unwrap();
    bufs.push((a_rec.dst, out_buf));
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g_rec).unwrap();

    // Step 0: record at pos=2.
    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_dispatched(expected_kernel);

    // Step 1: replay at pos=7 with new src1.
    let pos_buf = &bufs
        .iter()
        .find(|(id, _)| *id == a_rec.positions)
        .unwrap()
        .1;
    let src_buf = &bufs.iter().find(|(id, _)| *id == src_id).unwrap().1;
    be.upload(pos_buf.as_ref(), &i32_bytes(&[7])).unwrap();
    be.upload(src_buf.as_ref(), &f32_bytes(&src1)).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_replayed(expected_kernel);
    be.observe_dispatches(false);

    let cache_buf = &bufs.iter().find(|(id, _)| *id == cache_id).unwrap().1;
    let mut got = vec![0u8; byte_len];
    be.download(cache_buf.as_ref(), &mut got).unwrap();

    // CPU reference: write src0 at pos=2, then src1 at pos=7.
    let cpu = CpuBackend::new();
    let mut ref_bytes = vec![0u8; byte_len];
    for (pos, data) in [(2u32, &src0), (7u32, &src1)] {
        let mut cg = Graph::new();
        let s = cg.input(TensorDesc::new(vec![1, rs], DType::F32));
        let c = cg.input(TensorDesc::new(vec![cache_rows, rs], dtype));
        cg.push(Op::WriteKv {
            src: s,
            cache: c,
            rows: 1,
            row_stride: rs as u32,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        ref_bytes = run_readback(
            &cpu,
            &cg,
            &[(s, f32_bytes(data)), (c, ref_bytes)],
            c,
            byte_len,
        );
    }
    assert_eq!(got, ref_bytes, "WriteKv _dyn mismatch for {dtype:?}");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_dyn_q4_1_replays_at_live_position() {
    writekv_dyn_format_replays_at_live_position(DType::Q4_1, "writekv_dyn_q4_1");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_dyn_q5_0_replays_at_live_position() {
    writekv_dyn_format_replays_at_live_position(DType::Q5_0, "writekv_dyn_q5_0");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_dyn_q5_1_replays_at_live_position() {
    writekv_dyn_format_replays_at_live_position(DType::Q5_1, "writekv_dyn_q5_1");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_dyn_bf16_replays_at_live_position() {
    writekv_dyn_format_replays_at_live_position(DType::Bf16, "writekv_dyn_bf16");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn writekv_dyn_f32_replays_at_live_position() {
    writekv_dyn_format_replays_at_live_position(DType::F32, "writekv_dyn_f32");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn penalties_attn_temp_ssmax_and_mla_replay_at_live_position() {
    let be = MetalBackend::new().expect("metal backend");
    let cache_rows = 32usize;
    let vocab = 64usize;
    let hd = 16usize;
    let nh = 2usize;

    let build = |pos: u32| {
        let mut g = Graph::new();
        let a = push_mla_anchor(&mut g, cache_rows, pos);
        let at_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
        let at_out = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));
        g.push(Op::AttnTemp {
            x: at_in,
            dst: at_out,
            rows: 1,
            n: (nh * hd) as u32,
            pos,
            floor_scale: 4,
            scale: 0.25,
            offset: 1,
        });
        let ss_s = g.weight(TensorDesc::new(vec![nh], DType::F32));
        let ss_b = g.weight(TensorDesc::new(vec![nh], DType::F32));
        let ss_out = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
        g.push(Op::Ssmax {
            x: at_out,
            s: ss_s,
            b: ss_b,
            dst: ss_out,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            pos,
        });
        let logits = g.input(TensorDesc::new(vec![vocab], DType::F32));
        let hist = g.input(TensorDesc::new(vec![16], DType::U32));
        let state = g.input(TensorDesc::new(vec![vocab], DType::U32));
        g.push(Op::Penalties {
            x: logits,
            hist,
            state,
            n: vocab as u32,
            prompt_len: 3,
            seed_len: 3,
            last_n: 8,
            repeat: 1.25,
            presence: 0.3,
            frequency: 0.15,
            pos,
        });
        let logits_out = g.output(TensorDesc::new(vec![vocab], DType::F32));
        g.push(Op::Copy {
            src: logits,
            src_off: 0,
            dst: logits_out,
            dst_off: 0,
            n: vocab as u32,
        });
        (
            g, a, at_in, at_out, ss_s, ss_b, ss_out, logits, hist, state, logits_out,
        )
    };

    let at_vals = rand_f32(nh * hd, 300);
    let ss_s_vals = rand_f32(nh, 301);
    let ss_b_vals = rand_f32(nh, 302);
    let logits_vals = rand_f32(vocab, 303);
    let hist_vals: Vec<u32> = vec![1, 2, 3, 2, 5, 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let state_vals = vec![0u32; vocab];

    let (g_rec, a_rec, at_in, at_out, ss_s, ss_b, ss_out, logits, hist, state, logits_out) =
        build(3);
    let mut bound = anchor_inputs(&a_rec, cache_rows, 3, 400);
    bound.push((at_in, f32_bytes(&at_vals)));
    bound.push((ss_s, f32_bytes(&ss_s_vals)));
    bound.push((ss_b, f32_bytes(&ss_b_vals)));
    bound.push((logits, f32_bytes(&logits_vals)));
    bound.push((hist, u32_bytes(&hist_vals)));
    bound.push((state, u32_bytes(&state_vals)));

    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in &bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    for (id, elems) in [
        (a_rec.dst, nh * hd),
        (at_out, nh * hd),
        (ss_out, nh * hd),
        (logits_out, vocab),
    ] {
        bufs.push((id, be.alloc(elems * 4, BufferUsage::Activations).unwrap()));
    }
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g_rec).unwrap();

    // Record at pos=3.
    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_dispatched("mla_f16kv_dyn");
    be.assert_kernel_dispatched("attn_temp_f32_dyn");
    be.assert_kernel_dispatched("ssmax_f32_dyn");
    be.assert_kernel_dispatched("penalties_f32_dyn");

    // Replay at pos=11 with fresh logits.
    let pos_buf = &bufs
        .iter()
        .find(|(id, _)| *id == a_rec.positions)
        .unwrap()
        .1;
    let logits_buf = &bufs.iter().find(|(id, _)| *id == logits).unwrap().1;
    be.upload(pos_buf.as_ref(), &i32_bytes(&[11])).unwrap();
    be.upload(logits_buf.as_ref(), &f32_bytes(&logits_vals))
        .unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_replayed("mla_f16kv_dyn");
    be.assert_kernel_replayed("attn_temp_f32_dyn");
    be.assert_kernel_replayed("ssmax_f32_dyn");
    be.assert_kernel_replayed("penalties_f32_dyn");
    be.observe_dispatches(false);

    let read_f32 = |id: TensorId, n: usize| {
        let b = &bufs.iter().find(|(i, _)| *i == id).unwrap().1;
        let mut bytes = vec![0u8; n * 4];
        be.download(b.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };
    let got_mla = read_f32(a_rec.dst, nh * hd);
    let got_ss = read_f32(ss_out, nh * hd);
    let got_logits = read_f32(logits_out, vocab);

    // CPU reference at pos=11.
    let (
        g_ref,
        a_ref,
        at_in_r,
        _,
        ss_s_r,
        ss_b_r,
        ss_out_r,
        logits_r,
        hist_r,
        state_r,
        logits_out_r,
    ) = build(11);
    let mut cbound = anchor_inputs(&a_ref, cache_rows, 11, 400);
    cbound.push((at_in_r, f32_bytes(&at_vals)));
    cbound.push((ss_s_r, f32_bytes(&ss_s_vals)));
    cbound.push((ss_b_r, f32_bytes(&ss_b_vals)));
    cbound.push((logits_r, f32_bytes(&logits_vals)));
    cbound.push((hist_r, u32_bytes(&hist_vals)));
    cbound.push((state_r, u32_bytes(&state_vals)));
    let refs = run_multi(
        &CpuBackend::new(),
        &g_ref,
        &cbound,
        &[
            (a_ref.dst, nh * hd),
            (ss_out_r, nh * hd),
            (logits_out_r, vocab),
        ],
    );
    assert_close(&refs[0], &got_mla, 1e-4, "Mla _dyn replay");
    assert_close(&refs[1], &got_ss, 1e-5, "AttnTemp+Ssmax _dyn replay");
    assert_close(&refs[2], &got_logits, 1e-5, "Penalties _dyn replay");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn lightning_indexer_cand_topk_mask_and_index_pool_replay_at_live_position() {
    let be = MetalBackend::new().expect("metal backend");
    let cache_rows = 16usize;
    let hd = 16usize;
    let nh = 2usize;
    let top_k = 4u32;

    // `mask_len` is the mask's declared width: the capacity on the replay plan (live `kv_len`
    // grows with the position), and the live `kv_len` itself on the CPU graph, whose top-k mask
    // op writes exactly `rows * kv_len` slots.
    let build = |pos: u32, mask_len: usize| {
        let mut g = Graph::new();
        let a = push_mla_anchor(&mut g, cache_rows, pos);
        let lq = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let lk = g.input(TensorDesc::new(vec![cache_rows, hd], DType::F16));
        let lw = g.input(TensorDesc::new(vec![1, nh], DType::F32));
        let lidx = g.internal(TensorDesc::new(vec![1, top_k as usize], DType::I32));
        g.push(Op::LightningIndexer {
            q: lq,
            k_cache: lk,
            weights: lw,
            dst: lidx,
            rows: 1,
            kv_len: pos + 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            top_k,
            scale: 1.0 / ((nh * hd) as f32).sqrt(),
            pos,
            block_ratio: 1,
        });
        let mask = g.output(TensorDesc::new(vec![1, mask_len], DType::F32));
        g.push(Op::TopkMask {
            idx: lidx,
            dst: mask,
            rows: 1,
            kv_len: pos + 1,
            top_k,
            block_ratio: 1,
            pos,
            select_tail: false,
        });
        let cand_out = g.internal(TensorDesc::new(vec![1, 2], DType::I32));
        let lidx_cd = g.internal(TensorDesc::new(vec![1, top_k as usize], DType::I32));
        g.push(Op::LightningIndexerCand {
            q: lq,
            k_cache: lk,
            weights: lw,
            dst: lidx_cd,
            cand_src: None,
            cand_dst: Some(cand_out),
            rows: 1,
            kv_len: pos + 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            top_k,
            cand_block_size: 4,
            cand_top_k: 2,
            scale: 1.0 / ((nh * hd) as f32).sqrt(),
            pos,
            block_ratio: 1,
        });
        let lidx_cs = g.output(TensorDesc::new(vec![1, top_k as usize], DType::I32));
        g.push(Op::LightningIndexerCand {
            q: lq,
            k_cache: lk,
            weights: lw,
            dst: lidx_cs,
            cand_src: Some(cand_out),
            cand_dst: None,
            rows: 1,
            kv_len: pos + 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            top_k,
            cand_block_size: 4,
            cand_top_k: 2,
            scale: 1.0 / ((nh * hd) as f32).sqrt(),
            pos,
            block_ratio: 1,
        });
        // IndexPool + IndexPoolSelect
        let ip_k = g.input(TensorDesc::new(vec![cache_rows, 2 * hd], DType::F16));
        let pool_idxs = g.input(TensorDesc::new(vec![4, 4], DType::I32));
        let ape = g.weight(TensorDesc::new(vec![4, hd], DType::F32));
        let k_pooled = g.internal(TensorDesc::new(vec![4, hd], DType::F32));
        g.push(Op::IndexPool {
            k_cache: ip_k,
            pool_idxs,
            ape,
            dst: k_pooled,
            n_pool: 4,
            kpool: 4,
            n_embd: hd as u32,
        });
        let pool_mask = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let ips_out = g.output(TensorDesc::new(vec![1, cache_rows], DType::F32));
        g.push(Op::IndexPoolSelect {
            q: lq,
            k_pooled,
            weights: lw,
            pool_mask,
            pool_idxs,
            tail_idxs: None,
            dst: ips_out,
            rows: 1,
            kv_len: cache_rows as u32,
            n_pool: 4,
            kpool: 4,
            n_head: nh as u32,
            head_dim: hd as u32,
            n_top_pool: 2,
            scale: 1.0 / ((nh * hd) as f32).sqrt(),
            pos,
        });
        (
            g, a, lq, lk, lw, mask, lidx_cs, ip_k, pool_idxs, ape, pool_mask, ips_out,
        )
    };

    let lq_v = rand_f32(nh * hd, 500);
    let lk_v: Vec<u16> = rand_f32(cache_rows * hd, 501)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    let lw_v = rand_f32(nh, 502);
    let ip_k_v: Vec<u16> = rand_f32(cache_rows * 2 * hd, 503)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    let pool_idxs_v: Vec<i32> = (0..16).collect();
    let ape_v = rand_f32(4 * hd, 504);
    let pool_mask_v = vec![0.0f32; 4];

    let (g_rec, a_rec, lq, lk, lw, mask, lidx_cs, ip_k, pool_idxs, ape, pool_mask, ips_out) =
        build(7, cache_rows);
    let mut bound = anchor_inputs(&a_rec, cache_rows, 7, 510);
    bound.push((lq, f32_bytes(&lq_v)));
    bound.push((lk, bytemuck::cast_slice(&lk_v).to_vec()));
    bound.push((lw, f32_bytes(&lw_v)));
    bound.push((ip_k, bytemuck::cast_slice(&ip_k_v).to_vec()));
    bound.push((pool_idxs, i32_bytes(&pool_idxs_v)));
    bound.push((ape, f32_bytes(&ape_v)));
    bound.push((pool_mask, f32_bytes(&pool_mask_v)));

    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in &bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    for (id, elems) in [
        (a_rec.dst, 2 * 16),
        (mask, cache_rows),
        (lidx_cs, top_k as usize),
        (ips_out, cache_rows),
    ] {
        bufs.push((id, be.alloc(elems * 4, BufferUsage::Activations).unwrap()));
    }
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g_rec).unwrap();

    // Record at pos=7.
    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_dispatched("lightning_indexer_f16kv_dyn");
    be.assert_kernel_dispatched("topk_mask_fill_f32_dyn");
    be.assert_kernel_dispatched("topk_mask_set_f32_dyn");
    be.assert_kernel_dispatched("lightning_indexer_cand_dst_f16kv_dyn");
    be.assert_kernel_dispatched("lightning_indexer_cand_src_f16kv_dyn");
    be.assert_kernel_dispatched("index_pool_f16kv");
    be.assert_kernel_dispatched("index_pool_select_f32_dyn");

    // Replay at pos=13.
    let pos_buf = &bufs
        .iter()
        .find(|(id, _)| *id == a_rec.positions)
        .unwrap()
        .1;
    be.upload(pos_buf.as_ref(), &i32_bytes(&[13])).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_replayed("lightning_indexer_f16kv_dyn");
    be.assert_kernel_replayed("topk_mask_fill_f32_dyn");
    be.assert_kernel_replayed("topk_mask_set_f32_dyn");
    be.assert_kernel_replayed("lightning_indexer_cand_dst_f16kv_dyn");
    be.assert_kernel_replayed("lightning_indexer_cand_src_f16kv_dyn");
    be.assert_kernel_replayed("index_pool_f16kv");
    be.assert_kernel_replayed("index_pool_select_f32_dyn");
    be.observe_dispatches(false);

    let read_f32 = |id: TensorId, n: usize| {
        let b = &bufs.iter().find(|(i, _)| *i == id).unwrap().1;
        let mut bytes = vec![0u8; n * 4];
        be.download(b.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, f32>(&bytes).to_vec()
    };
    let got_mask = read_f32(mask, cache_rows);
    let got_cs = read_f32(lidx_cs, top_k as usize);
    let got_ips = read_f32(ips_out, cache_rows);

    let (g_ref, a_ref, lq_r, lk_r, lw_r, mask_r, lidx_cs_r, ip_k_r, pi_r, ape_r, pm_r, ips_r) =
        build(13, 14);
    let mut cbound = anchor_inputs(&a_ref, cache_rows, 13, 510);
    cbound.push((lq_r, f32_bytes(&lq_v)));
    cbound.push((lk_r, bytemuck::cast_slice(&lk_v).to_vec()));
    cbound.push((lw_r, f32_bytes(&lw_v)));
    cbound.push((ip_k_r, bytemuck::cast_slice(&ip_k_v).to_vec()));
    cbound.push((pi_r, i32_bytes(&pool_idxs_v)));
    cbound.push((ape_r, f32_bytes(&ape_v)));
    cbound.push((pm_r, f32_bytes(&pool_mask_v)));
    let refs = run_multi(
        &CpuBackend::new(),
        &g_ref,
        &cbound,
        &[
            (mask_r, 14),
            (lidx_cs_r, top_k as usize),
            (ips_r, cache_rows),
        ],
    );
    // Compares only the live `kv_len = 14` span; the capacity tail the replay plan declares is
    // not compared.
    assert_eq!(&got_mask[..14], &refs[0][..14], "TopkMask _dyn replay");
    assert_eq!(got_cs, refs[1], "LightningIndexerCand _dyn replay");
    assert_eq!(got_ips, refs[2], "IndexPool+IndexPoolSelect _dyn replay");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn msa_indexer_and_attention_replay_at_live_position() {
    let be = MetalBackend::new().expect("metal backend");
    let cache_rows = 16usize;
    let hd = 32usize;
    let nh = 2usize;
    let nkv = 1usize;
    let block_size = 4u32;
    let top_k = 2u32;

    let build = |pos: u32| {
        let mut g = Graph::new();
        let rx = g.input(TensorDesc::new(vec![1, 1, hd], DType::F32));
        let positions = g.input(TensorDesc::new(vec![1], DType::I32));
        let rdst = g.internal(TensorDesc::new(vec![1, 1, hd], DType::F32));
        g.push(Op::Rope {
            x: rx,
            positions,
            dst: rdst,
            rows: 1,
            n_head: 1,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            neox: false,
            backward: false,
            x_off: 0,
            bias: None,
        });
        let iq = g.input(TensorDesc::new(vec![1, nkv, hd], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let v_cache = g.input(TensorDesc::new(vec![cache_rows, nkv, hd], DType::F16));
        let block_idx = g.internal(TensorDesc::new(vec![1, nkv, top_k as usize], DType::I32));
        g.push(Op::MsaIndexer {
            q: iq,
            k_cache,
            dst: block_idx,
            rows: 1,
            kv_len: pos + 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            block_size,
            top_k,
            local_blocks: 1,
            pos,
        });
        let aq = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
        g.push(Op::MsaAttention {
            q: aq,
            k_cache,
            v_cache,
            block_idx,
            dst,
            rows: 1,
            kv_len: pos + 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            block_size,
            top_k,
            pos,
        });
        (g, rx, positions, iq, aq, k_cache, v_cache, dst)
    };

    let rx_v = rand_f32(hd, 600);
    let iq_v = rand_f32(nkv * hd, 601);
    let aq_v = rand_f32(nh * hd, 602);
    let k_v: Vec<u16> = rand_f32(cache_rows * nkv * hd, 603)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();
    let v_v: Vec<u16> = rand_f32(cache_rows * nkv * hd, 604)
        .into_iter()
        .map(|x| half::f16::from_f32(x).to_bits())
        .collect();

    let (g_rec, rx, positions, iq, aq, k_cache, v_cache, dst) = build(7);
    let bound = vec![
        (rx, f32_bytes(&rx_v)),
        (positions, i32_bytes(&[7])),
        (iq, f32_bytes(&iq_v)),
        (aq, f32_bytes(&aq_v)),
        (k_cache, bytemuck::cast_slice(&k_v).to_vec()),
        (v_cache, bytemuck::cast_slice(&v_v).to_vec()),
    ];
    let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
    for (id, bytes) in &bound {
        let b = be
            .alloc(bytes.len().max(4), BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        bufs.push((*id, b));
    }
    bufs.push((
        dst,
        be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap(),
    ));
    let mut binds = Bindings::new();
    for (id, b) in &bufs {
        binds.bind(*id, b.as_ref());
    }
    let plan = be.compile(&g_rec).unwrap();

    be.observe_dispatches(true);
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_dispatched("msa_indexer_f16kv_dyn");
    be.assert_kernel_dispatched("msa_attention_f16kv_dyn");

    let pos_buf = &bufs.iter().find(|(id, _)| *id == positions).unwrap().1;
    be.upload(pos_buf.as_ref(), &i32_bytes(&[13])).unwrap();
    be.execute(plan.as_ref(), &binds).unwrap();
    be.sync().unwrap();
    be.assert_kernel_replayed("msa_indexer_f16kv_dyn");
    be.assert_kernel_replayed("msa_attention_f16kv_dyn");
    be.observe_dispatches(false);

    let out_b = &bufs.iter().find(|(id, _)| *id == dst).unwrap().1;
    let mut bytes = vec![0u8; nh * hd * 4];
    be.download(out_b.as_ref(), &mut bytes).unwrap();
    let got = bytemuck::cast_slice::<u8, f32>(&bytes).to_vec();

    let (g_ref, rx_r, pos_r, iq_r, aq_r, k_r, v_r, dst_r) = build(13);
    let expected = run(
        &CpuBackend::new(),
        &g_ref,
        &[
            (rx_r, f32_bytes(&rx_v)),
            (pos_r, i32_bytes(&[13])),
            (iq_r, f32_bytes(&iq_v)),
            (aq_r, f32_bytes(&aq_v)),
            (k_r, bytemuck::cast_slice(&k_v).to_vec()),
            (v_r, bytemuck::cast_slice(&v_v).to_vec()),
        ],
        dst_r,
        nh * hd,
    );
    assert_close(&expected, &got, 1e-4, "MsaIndexer+MsaAttention _dyn replay");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn strided_ops_and_softmax_scale_buf_match_cpu() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();

    // 1. Softmax { scale_buf } replayed with two different scales on the same plan.
    {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![2, 64], DType::F32));
        let sb = g.input(TensorDesc::new(vec![1], DType::F32));
        let dst = g.output(TensorDesc::new(vec![2, 64], DType::F32));
        g.push(Op::Softmax {
            x,
            dst,
            rows: 2,
            dim: 64,
            scale: 1.0,
            scale_buf: Some(sb),
        });
        let xv = rand_f32(128, 700);
        let plan = be.compile(&g).unwrap();
        let bx = be.alloc(128 * 4, BufferUsage::Activations).unwrap();
        let bsb = be.alloc(4, BufferUsage::Activations).unwrap();
        let bd = be.alloc(128 * 4, BufferUsage::Activations).unwrap();
        be.upload(bx.as_ref(), &f32_bytes(&xv)).unwrap();
        let mut binds = Bindings::new();
        binds.bind(x, bx.as_ref());
        binds.bind(sb, bsb.as_ref());
        binds.bind(dst, bd.as_ref());
        for sc in [0.5f32, 2.25f32] {
            be.upload(bsb.as_ref(), &f32_bytes(&[sc])).unwrap();
            be.execute(plan.as_ref(), &binds).unwrap();
            be.sync().unwrap();
            let mut bytes = vec![0u8; 128 * 4];
            be.download(bd.as_ref(), &mut bytes).unwrap();
            let got = bytemuck::cast_slice::<u8, f32>(&bytes);
            let exp = run(
                &cpu,
                &g,
                &[(x, f32_bytes(&xv)), (sb, f32_bytes(&[sc]))],
                dst,
                128,
            );
            assert_close(&exp, got, 1e-5, &format!("Softmax scale_buf={sc}"));
        }
    }

    // 2. Strided Rope (x_stride, x_off, bias) + Strided WriteKv (src_off, src_stride, bias).
    {
        let (rows, nh, hd, stride, off) = (2usize, 2usize, 16usize, 80usize, 16usize);
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows, stride], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows], DType::I32));
        let bias = g.weight(TensorDesc::new(vec![nh * hd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
        g.push(Op::Rope {
            x,
            positions: pos,
            dst,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e4,
            freq_factors: None,
            x_stride: stride as u32,
            x_off: off as u32,
            bias: Some(bias),
            neox: true,
            backward: false,
        });
        let cache = g.input(TensorDesc::new(vec![4, nh * hd], DType::F16));
        g.push(Op::WriteKv {
            src: x,
            cache,
            rows: rows as u32,
            row_stride: (nh * hd) as u32,
            pos: 1,
            src_off: off as u32,
            src_stride: stride as u32,
            bias: Some(bias),
        });
        let xv = rand_f32(rows * stride, 710);
        let bv = rand_f32(nh * hd, 711);
        let bound = vec![
            (x, f32_bytes(&xv)),
            (pos, i32_bytes(&[3, 4])),
            (bias, f32_bytes(&bv)),
            (cache, vec![0u8; 4 * nh * hd * 2]),
        ];
        let got_rope = run(&be, &g, &bound, dst, rows * nh * hd);
        let exp_rope = run(&cpu, &g, &bound, dst, rows * nh * hd);
        assert_close(&exp_rope, &got_rope, 1e-4, "strided Rope with bias");
        let got_kv = run_readback(&be, &g, &bound, cache, 4 * nh * hd * 2);
        let exp_kv = run_readback(&cpu, &g, &bound, cache, 4 * nh * hd * 2);
        assert_eq!(got_kv, exp_kv, "strided WriteKv with bias");
    }

    // 3. Strided DeltaNet (src_stride > 0).
    {
        let (rows, nv, nk, kd, vd) = (2usize, 2usize, 2usize, 32usize, 16usize);
        let stride = 2 * nk * kd + nv * vd + 16;
        let mut g = Graph::new();
        let qkv = g.input(TensorDesc::new(vec![rows, stride], DType::F32));
        let b = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
        let a = g.input(TensorDesc::new(vec![rows, nv], DType::F32));
        let ac = g.weight(TensorDesc::new(vec![nv], DType::F32));
        let dtb = g.weight(TensorDesc::new(vec![nv], DType::F32));
        let state = g.input(TensorDesc::new(vec![nv, kd, vd], DType::F32));
        let dst = g.output(TensorDesc::new(vec![rows, nv, vd], DType::F32));
        g.push(Op::DeltaNet {
            q: qkv,
            k: qkv,
            v: qkv,
            b,
            a,
            a_coef: ac,
            dt_bias: dtb,
            state,
            dst,
            rows: rows as u32,
            n_vhead: nv as u32,
            n_khead: nk as u32,
            head_k: kd as u32,
            head_v: vd as u32,
            eps: 1e-6,
            grouped_heads: true,
            src_stride: stride as u32,
        });
        let bound = vec![
            (qkv, f32_bytes(&rand_f32(rows * stride, 720))),
            (b, f32_bytes(&rand_f32(rows * nv, 721))),
            (a, f32_bytes(&rand_f32(rows * nv, 722))),
            (ac, f32_bytes(&[-0.5, -0.3])),
            (dtb, f32_bytes(&[0.1, -0.2])),
            (state, f32_bytes(&rand_f32(nv * kd * vd, 723))),
        ];
        let got = run(&be, &g, &bound, dst, rows * nv * vd);
        let exp = run(&cpu, &g, &bound, dst, rows * nv * vd);
        assert_close(&exp, &got, 1e-4, "strided DeltaNet");
    }

    // 4. Strided QkNorm (x_stride > 0) vs packed QkNorm on the same extracted heads.
    {
        let (rows, nh, hd, head_stride) = (2usize, 2usize, 32usize, 64usize);
        let stride = nh * head_stride;
        let xv = rand_f32(rows * stride, 730);
        let wv = rand_f32(hd, 731);
        let mut packed = Vec::with_capacity(rows * nh * hd);
        for r in 0..rows {
            for h in 0..nh {
                let base = r * stride + h * head_stride;
                packed.extend_from_slice(&xv[base..base + hd]);
            }
        }
        let mut g_strided = Graph::new();
        let xs = g_strided.input(TensorDesc::new(vec![rows, stride], DType::F32));
        let ws = g_strided.weight(TensorDesc::new(vec![hd], DType::F32));
        let ds = g_strided.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g_strided.push(Op::QkNorm {
            x: xs,
            weight: Some(ws),
            dst: ds,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            eps: 1e-6,
            x_stride: stride as u32,
        });
        let mut g_packed = Graph::new();
        let xp = g_packed.input(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        let wp = g_packed.weight(TensorDesc::new(vec![hd], DType::F32));
        let dp = g_packed.output(TensorDesc::new(vec![rows, nh, hd], DType::F32));
        g_packed.push(Op::QkNorm {
            x: xp,
            weight: Some(wp),
            dst: dp,
            rows: rows as u32,
            n_head: nh as u32,
            head_dim: hd as u32,
            eps: 1e-6,
            x_stride: 0,
        });
        let got = run(
            &be,
            &g_strided,
            &[(xs, f32_bytes(&xv)), (ws, f32_bytes(&wv))],
            ds,
            rows * nh * hd,
        );
        let exp = run(
            &cpu,
            &g_packed,
            &[(xp, f32_bytes(&packed)), (wp, f32_bytes(&wv))],
            dp,
            rows * nh * hd,
        );
        assert_close(&exp, &got, 1e-5, "strided QkNorm");
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn plain_rope_dyn_replay_is_bit_identical_to_static() {
    let be = MetalBackend::new().expect("metal backend");
    let cpu = CpuBackend::new();
    let cache_rows = 32usize;
    let nh = 4usize;
    let hd = 32usize;

    for (case_idx, (neox, backward, rope_dim, with_ff)) in [
        (false, false, 32u32, false),
        (true, false, 32u32, false),
        (false, false, 16u32, true),
        (true, true, 16u32, true),
    ]
    .into_iter()
    .enumerate()
    {
        let build = |pos: u32, for_static: bool| {
            let mut g = Graph::new();
            let a = push_mla_anchor(&mut g, cache_rows, pos);
            let rx = g.input(TensorDesc::new(vec![1, nh, hd], DType::F32));
            let ff = with_ff
                .then(|| g.input(TensorDesc::new(vec![(rope_dim / 2) as usize], DType::F32)));
            let rdst = g.output(TensorDesc::new(vec![1, nh, hd], DType::F32));
            g.push(Op::Rope {
                x: rx,
                positions: a.positions,
                dst: rdst,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim,
                theta: 1e4,
                freq_factors: ff,
                x_stride: 0,
                x_off: 0,
                bias: None,
                neox,
                backward,
            });
            if for_static {
                g.no_decode_replay = true;
            }
            (g, a, rx, ff, rdst)
        };

        let rx_vals = rand_f32(nh * hd, 8100 + case_idx as u64 * 11);
        let ff_vals: Vec<f32> = (0..(rope_dim / 2) as usize)
            .map(|k| 1.0 + 0.15 * k as f32)
            .collect();

        let (g_dyn, a_dyn, rx_id, ff_id, rdst_id) = build(3, false);
        let mut bound = anchor_inputs(&a_dyn, cache_rows, 3, 8200 + case_idx as u64 * 7);
        bound.push((rx_id, f32_bytes(&rx_vals)));
        if let Some(fid) = ff_id {
            bound.push((fid, f32_bytes(&ff_vals)));
        }

        let mut bufs: Vec<(TensorId, Box<dyn Buffer>)> = Vec::new();
        for (id, bytes) in &bound {
            let b = be
                .alloc(bytes.len().max(4), BufferUsage::Activations)
                .unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            bufs.push((*id, b));
        }
        bufs.push((
            a_dyn.dst,
            be.alloc(2 * 16 * 4, BufferUsage::Activations).unwrap(),
        ));
        bufs.push((
            rdst_id,
            be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap(),
        ));
        let mut binds = Bindings::new();
        for (id, b) in &bufs {
            binds.bind(*id, b.as_ref());
        }
        let plan = be.compile(&g_dyn).unwrap();

        // Step 0: record at pos=3.
        be.observe_dispatches(true);
        be.execute(plan.as_ref(), &binds).unwrap();
        be.sync().unwrap();
        be.assert_kernel_dispatched("rope_f32_dyn");

        // Step 1 & 2: replay at live positions 11 and 29.
        let pos_buf = &bufs
            .iter()
            .find(|(id, _)| *id == a_dyn.positions)
            .unwrap()
            .1;
        let out_buf = &bufs.iter().find(|(id, _)| *id == rdst_id).unwrap().1;
        for live_pos in [11i32, 29i32] {
            be.upload(pos_buf.as_ref(), &i32_bytes(&[live_pos]))
                .unwrap();
            be.execute(plan.as_ref(), &binds).unwrap();
            be.sync().unwrap();
            be.assert_kernel_replayed("rope_f32_dyn");

            let mut got_bytes = vec![0u8; nh * hd * 4];
            be.download(out_buf.as_ref(), &mut got_bytes).unwrap();
            let got = bytemuck::cast_slice::<u8, f32>(&got_bytes).to_vec();

            // Static Metal execution at the same live position: must be bit-identical.
            let (g_st, a_st, rx_st, ff_st, rdst_st) = build(live_pos as u32, true);
            let mut sbound = anchor_inputs(&a_st, cache_rows, live_pos, 8200 + case_idx as u64 * 7);
            sbound.push((rx_st, f32_bytes(&rx_vals)));
            if let Some(fid) = ff_st {
                sbound.push((fid, f32_bytes(&ff_vals)));
            }
            let got_static = run(&be, &g_st, &sbound, rdst_st, nh * hd);
            let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            let static_bits: Vec<u32> = got_static.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, static_bits,
                "plain Op::Rope _dyn replay diverged from static rope_f32 \
                 (neox={neox} backward={backward} rope_dim={rope_dim} ff={with_ff} pos={live_pos})"
            );

            // Also cross-check against CPU reference.
            let cpu_ref = run(&cpu, &g_st, &sbound, rdst_st, nh * hd);
            assert_close(
                &cpu_ref,
                &got,
                1e-4,
                &format!(
                    "plain Op::Rope _dyn vs CPU (neox={neox} backward={backward} \
                     rope_dim={rope_dim} ff={with_ff} pos={live_pos})"
                ),
            );
        }
        be.observe_dispatches(false);
    }
}
