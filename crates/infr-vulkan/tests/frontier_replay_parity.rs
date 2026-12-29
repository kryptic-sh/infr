//! Live Vulkan GPU parity tests for frontier decode-replay (`_dyn`) kernels and op parity:
//! - Record-once decode replay (`_dyn`) for `Op::LightningIndexer` (plain & fused `TopkMask`),
//!   `Op::LightningIndexerCand` (source + consumer), `Op::MsaIndexer` + `Op::MsaAttention`
//!   (pure-MSA decode graph), and `Op::IndexPool` + `Op::IndexPoolSelect` (plain & `tail_idxs`).
//! - `F32` and `Bf16` KV cache decode replay readers (`attn_kv_dyn_{f32,bf16}*` and
//!   `attn_partial_dynac_{f32,bf16}*`), exercising `store_kv_f32_dyn` and `store_kv_bf16_dyn`.
//! - `Op::MoeRoute { dst_scores: Some(_) }` across all 4 `MoeGating` modes, `router_b`,
//!   `exp_probs_b`, and group-limited routing.
//!
//! Run on a Vulkan GPU:
//! `cargo test -p infr-vulkan --test frontier_replay_parity --locked -- --ignored --nocapture`

#![cfg(not(target_os = "macos"))]

use std::sync::Arc;

use infr_core::DType;
use infr_core::Graph;
use infr_core::Op;
use infr_core::TensorDesc;
use infr_core::backend::Backend;
use infr_core::backend::Bindings;
use infr_core::backend::BufferUsage;
use infr_core::config::Config;
use infr_core::graph::AttnMask;
use infr_core::graph::MoeGating;
use infr_vulkan::VulkanBackend;

fn hashed(i: usize, salt: u64) -> f32 {
    let h = infr_testkit::gguf::splitmix64((i as u64) ^ (salt << 40));
    (h >> 40) as f32 / (1u64 << 24) as f32 - 0.5
}

fn bytes_from_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_from_u32(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_from_f16(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn u32_from_bytes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn new_backend(replay: bool) -> Option<VulkanBackend> {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.replay = replay;
    cfg.kernels.vulkan.gpu_pos = false;
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut m = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        m = m.max((x - y).abs());
    }
    m
}

/// Coupled `F32` and `Bf16` KV decode graphs replay through `store_kv_{f32,bf16}_dyn` and both
/// `attn_partial_dynac_{f32,bf16}_bda` (split-K, `cap_rows = 128`) and
/// `attn_kv_dyn_{f32,bf16}[_sinks]_bda` (scalar, `cap_rows = 16`) with one recording across
/// consecutive decode positions, matching the static path.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn f32_and_bf16_kv_decode_replays_match_static() {
    let Some(be_replay) = new_backend(true) else {
        return;
    };
    let Some(be_static) = new_backend(false) else {
        return;
    };
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let qrow = nh * hd;
    let kvrow = nkv * hd;

    for dt in [DType::F32, DType::Bf16, DType::Q8_0] {
        for &(cap_rows, with_sinks) in &[(128usize, false), (16usize, false), (16usize, true)] {
            let mut g = Graph::new();
            let q_in = g.input(TensorDesc::new(vec![1, qrow], DType::F32));
            let k_in = g.input(TensorDesc::new(vec![1, kvrow], DType::F32));
            let v_in = g.input(TensorDesc::new(vec![1, kvrow], DType::F32));
            let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
            let pos_t = g.input(TensorDesc::new(vec![1], DType::I32));
            let kc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
            let vc = g.input(TensorDesc::new(vec![cap_rows, kvrow], dt));
            let sinks_t = with_sinks.then(|| g.weight(TensorDesc::new(vec![nh], DType::F32)));
            let qa = g.internal(TensorDesc::new(vec![1, qrow], DType::F16));
            let ka = g.internal(TensorDesc::new(vec![1, kvrow], DType::F16));
            let dst = g.output(TensorDesc::new(vec![1, qrow], DType::F32));

            g.push(Op::QkNormRope {
                x: q_in,
                weight: qw,
                positions: pos_t,
                dst: qa,
                rows: 1,
                n_head: nh as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e6,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::QkNormRope {
                x: k_in,
                weight: qw,
                positions: pos_t,
                dst: ka,
                rows: 1,
                n_head: nkv as u32,
                head_dim: hd as u32,
                rope_dim: hd as u32,
                theta: 1e6,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
            g.push(Op::WriteKv {
                src: ka,
                cache: kc,
                rows: 1,
                row_stride: kvrow as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::WriteKv {
                src: v_in,
                cache: vc,
                rows: 1,
                row_stride: kvrow as u32,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g.push(Op::Attention {
                q: qa,
                k_cache: kc,
                v_cache: vc,
                dst,
                rows: 1,
                kv_len: 1,
                n_head: nh as u32,
                n_kv: nkv as u32,
                head_dim: hd as u32,
                scale: 1.0 / (hd as f32).sqrt(),
                mask: AttnMask::Causal,
                pos: 0,
                sinks: sinks_t,
                key_bias: None,
                comp: None,
            });

            let rec_before = be_replay.decode_recordings();
            let plan_r = be_replay.compile(&g).expect("compile replay");
            let cache_bytes = match dt {
                DType::F32 => cap_rows * kvrow * 4,
                DType::Bf16 => cap_rows * kvrow * 2,
                DType::Q8_0 => (cap_rows * kvrow) + (cap_rows * kvrow / 32) * 2,
                _ => unreachable!(),
            };
            let q_r = be_replay
                .alloc(qrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let k_r = be_replay
                .alloc(kvrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let v_r = be_replay
                .alloc(kvrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let qw_r = be_replay
                .alloc(hd * 4, BufferUsage::Weights)
                .expect("alloc");
            let pos_r = be_replay.alloc(4, BufferUsage::Staging).expect("alloc");
            let kc_r = be_replay
                .alloc(cache_bytes, BufferUsage::KvCache)
                .expect("alloc");
            let vc_r = be_replay
                .alloc(cache_bytes, BufferUsage::KvCache)
                .expect("alloc");
            let dst_r = be_replay
                .alloc(qrow * 4, BufferUsage::Readback)
                .expect("alloc");
            let sinks_r = with_sinks.then(|| {
                let b = be_replay
                    .alloc(nh * 4, BufferUsage::Weights)
                    .expect("alloc");
                let sv: Vec<f32> = (0..nh).map(|i| hashed(i, 77)).collect();
                be_replay.upload(b.as_ref(), &bytes_from_f32(&sv)).unwrap();
                b
            });

            let q_s = be_static
                .alloc(qrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let k_s = be_static
                .alloc(kvrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let v_s = be_static
                .alloc(kvrow * 4, BufferUsage::Activations)
                .expect("alloc");
            let qw_s = be_static
                .alloc(hd * 4, BufferUsage::Weights)
                .expect("alloc");
            let pos_s = be_static.alloc(4, BufferUsage::Staging).expect("alloc");
            let kc_s = be_static
                .alloc(cache_bytes, BufferUsage::KvCache)
                .expect("alloc");
            let vc_s = be_static
                .alloc(cache_bytes, BufferUsage::KvCache)
                .expect("alloc");
            let dst_s = be_static
                .alloc(qrow * 4, BufferUsage::Readback)
                .expect("alloc");
            let sinks_s = with_sinks.then(|| {
                let b = be_static
                    .alloc(nh * 4, BufferUsage::Weights)
                    .expect("alloc");
                let sv: Vec<f32> = (0..nh).map(|i| hashed(i, 77)).collect();
                be_static.upload(b.as_ref(), &bytes_from_f32(&sv)).unwrap();
                b
            });

            let qw_data: Vec<f32> = (0..hd).map(|i| 1.0 + 0.1 * hashed(i, 11)).collect();
            be_replay
                .upload(qw_r.as_ref(), &bytes_from_f32(&qw_data))
                .unwrap();
            be_static
                .upload(qw_s.as_ref(), &bytes_from_f32(&qw_data))
                .unwrap();

            let mut bind_r = Bindings::new();
            bind_r.bind(q_in, q_r.as_ref());
            bind_r.bind(k_in, k_r.as_ref());
            bind_r.bind(v_in, v_r.as_ref());
            bind_r.bind(qw, qw_r.as_ref());
            bind_r.bind(pos_t, pos_r.as_ref());
            bind_r.bind(kc, kc_r.as_ref());
            bind_r.bind(vc, vc_r.as_ref());
            bind_r.bind(dst, dst_r.as_ref());
            if let (Some(st), Some(sb)) = (sinks_t, sinks_r.as_ref()) {
                bind_r.bind(st, sb.as_ref());
            }

            let mut bind_s = Bindings::new();
            bind_s.bind(q_in, q_s.as_ref());
            bind_s.bind(k_in, k_s.as_ref());
            bind_s.bind(v_in, v_s.as_ref());
            bind_s.bind(qw, qw_s.as_ref());
            bind_s.bind(pos_t, pos_s.as_ref());
            bind_s.bind(kc, kc_s.as_ref());
            bind_s.bind(vc, vc_s.as_ref());
            bind_s.bind(dst, dst_s.as_ref());
            if let (Some(st), Some(sb)) = (sinks_t, sinks_s.as_ref()) {
                bind_s.bind(st, sb.as_ref());
            }

            for step in 0u32..6 {
                let qv: Vec<f32> = (0..qrow).map(|i| hashed(i, 100 + step as u64)).collect();
                let kv: Vec<f32> = (0..kvrow).map(|i| hashed(i, 200 + step as u64)).collect();
                let vv: Vec<f32> = (0..kvrow).map(|i| hashed(i, 300 + step as u64)).collect();
                be_replay
                    .upload(q_r.as_ref(), &bytes_from_f32(&qv))
                    .unwrap();
                be_replay
                    .upload(k_r.as_ref(), &bytes_from_f32(&kv))
                    .unwrap();
                be_replay
                    .upload(v_r.as_ref(), &bytes_from_f32(&vv))
                    .unwrap();
                be_replay
                    .upload(pos_r.as_ref(), &step.to_le_bytes())
                    .unwrap();

                be_static
                    .upload(q_s.as_ref(), &bytes_from_f32(&qv))
                    .unwrap();
                be_static
                    .upload(k_s.as_ref(), &bytes_from_f32(&kv))
                    .unwrap();
                be_static
                    .upload(v_s.as_ref(), &bytes_from_f32(&vv))
                    .unwrap();
                be_static
                    .upload(pos_s.as_ref(), &step.to_le_bytes())
                    .unwrap();

                // Update static graph's pos/kv_len for this step.
                let mut gs = g.clone();
                for op in &mut gs.ops {
                    match op {
                        Op::WriteKv { pos, .. } => *pos = step,
                        Op::Attention { pos, kv_len, .. } => {
                            *pos = step;
                            *kv_len = step + 1;
                        }
                        _ => {}
                    }
                }
                let plan_s = be_static.compile(&gs).expect("compile static");

                be_replay
                    .execute(plan_r.as_ref(), &bind_r)
                    .expect("exec replay");
                be_static
                    .execute(plan_s.as_ref(), &bind_s)
                    .expect("exec static");

                let mut out_r = vec![0u8; qrow * 4];
                let mut out_s = vec![0u8; qrow * 4];
                be_replay.download(dst_r.as_ref(), &mut out_r).unwrap();
                be_static.download(dst_s.as_ref(), &mut out_s).unwrap();
                let diff = max_abs_diff(&f32_from_bytes(&out_r), &f32_from_bytes(&out_s));
                // Replay reads F32/Bf16 KV directly; static prepass rounds KV through F16 scratch.
                let tol = 2e-3;
                assert!(
                    diff < tol,
                    "KV {dt:?} cap_rows={cap_rows} sinks={with_sinks} step={step}: max_abs_diff={diff} >= {tol}"
                );
            }
            assert_eq!(
                be_replay.decode_recordings() - rec_before,
                1,
                "KV {dt:?} cap_rows={cap_rows} sinks={with_sinks}: expected exactly 1 decode recording"
            );
        }
    }
}

/// `Op::LightningIndexer` (plain + fused `TopkMask`) and `Op::LightningIndexerCand` (source +
/// consumer) replay with one recording across consecutive decode positions and match static
/// selection bit-for-bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn lightning_indexer_and_cand_decode_replay_matches_static() {
    let Some(be_replay) = new_backend(true) else {
        return;
    };
    let Some(be_static) = new_backend(false) else {
        return;
    };
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let idx_nh = 4usize;
    let idx_hd = 32usize;
    let cap_rows = 32usize;
    let top_k = 4u32;
    let cand_block_size = 4u32;
    let cand_top_k = 2u32;

    let mut g = Graph::new();
    let q_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
    let k_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
    let v_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
    let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos_t = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
    let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F16));
    let ka = g.internal(TensorDesc::new(vec![1, nkv * hd], DType::F16));
    let attn_dst = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));

    let iq = g.input(TensorDesc::new(vec![1, idx_nh * idx_hd], DType::F32));
    let ik = g.input(TensorDesc::new(vec![cap_rows, idx_hd], DType::F16));
    let iw = g.input(TensorDesc::new(vec![1, idx_nh], DType::F32));
    let lidx_dst = g.output(TensorDesc::new(vec![1, top_k as usize], DType::I32));
    let lidx_mask = g.output(TensorDesc::new(vec![1, cap_rows], DType::F32));
    let cand_src_dst = g.output(TensorDesc::new(vec![1, top_k as usize], DType::I32));
    let cand_blocks = g.output(TensorDesc::new(vec![1, cand_top_k as usize], DType::I32));
    let cand_cons_dst = g.output(TensorDesc::new(vec![1, top_k as usize], DType::I32));

    g.push(Op::QkNormRope {
        x: q_in,
        weight: qw,
        positions: pos_t,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::QkNormRope {
        x: k_in,
        weight: qw,
        positions: pos_t,
        dst: ka,
        rows: 1,
        n_head: nkv as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::WriteKv {
        src: ka,
        cache: kc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: v_in,
        cache: vc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::Attention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        dst: attn_dst,
        rows: 1,
        kv_len: 1,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let idx_scale = 1.0 / ((idx_nh * idx_hd) as f32).sqrt();
    // Fused LightningIndexer + TopkMask
    g.push(Op::LightningIndexer {
        q: iq,
        k_cache: ik,
        weights: iw,
        dst: lidx_dst,
        rows: 1,
        kv_len: cap_rows as u32,
        n_head: idx_nh as u32,
        head_dim: idx_hd as u32,
        top_k,
        scale: idx_scale,
        pos: 0,
        block_ratio: 1,
    });
    g.push(Op::TopkMask {
        idx: lidx_dst,
        dst: lidx_mask,
        rows: 1,
        kv_len: cap_rows as u32,
        top_k,
        block_ratio: 1,
        pos: 0,
        select_tail: false,
    });
    // Source LightningIndexerCand -> Consumer LightningIndexerCand
    g.push(Op::LightningIndexerCand {
        q: iq,
        k_cache: ik,
        weights: iw,
        dst: cand_src_dst,
        cand_src: None,
        cand_dst: Some(cand_blocks),
        rows: 1,
        kv_len: cap_rows as u32,
        n_head: idx_nh as u32,
        head_dim: idx_hd as u32,
        top_k,
        cand_block_size,
        cand_top_k,
        scale: idx_scale,
        pos: 0,
        block_ratio: 1,
    });
    g.push(Op::LightningIndexerCand {
        q: iq,
        k_cache: ik,
        weights: iw,
        dst: cand_cons_dst,
        cand_src: Some(cand_blocks),
        cand_dst: None,
        rows: 1,
        kv_len: cap_rows as u32,
        n_head: idx_nh as u32,
        head_dim: idx_hd as u32,
        top_k,
        cand_block_size,
        cand_top_k,
        scale: idx_scale,
        pos: 0,
        block_ratio: 1,
    });

    let rec_before = be_replay.decode_recordings();
    let plan_r = be_replay.compile(&g).expect("compile replay");

    let alloc_all = |be: &VulkanBackend| {
        let q = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let k = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
        let v = be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap();
        let qw_b = be.alloc(hd * 4, BufferUsage::Weights).unwrap();
        let pos_b = be.alloc(4, BufferUsage::Staging).unwrap();
        let kc_b = be
            .alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
            .unwrap();
        let vc_b = be
            .alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
            .unwrap();
        let ad = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
        let iq_b = be
            .alloc(idx_nh * idx_hd * 4, BufferUsage::Activations)
            .unwrap();
        let ik_b = be
            .alloc(cap_rows * idx_hd * 2, BufferUsage::KvCache)
            .unwrap();
        let iw_b = be.alloc(idx_nh * 4, BufferUsage::Activations).unwrap();
        let ld = be.alloc(top_k as usize * 4, BufferUsage::Readback).unwrap();
        let lm = be.alloc(cap_rows * 4, BufferUsage::Readback).unwrap();
        let csd = be.alloc(top_k as usize * 4, BufferUsage::Readback).unwrap();
        let cb = be
            .alloc(cand_top_k as usize * 4, BufferUsage::Readback)
            .unwrap();
        let ccd = be.alloc(top_k as usize * 4, BufferUsage::Readback).unwrap();
        (
            q, k, v, qw_b, pos_b, kc_b, vc_b, ad, iq_b, ik_b, iw_b, ld, lm, csd, cb, ccd,
        )
    };
    let br = alloc_all(&be_replay);
    let bs = alloc_all(&be_static);

    let qw_data: Vec<f32> = (0..hd).map(|i| 1.0 + 0.1 * hashed(i, 3)).collect();
    let ik_data: Vec<f32> = (0..cap_rows * idx_hd).map(|i| hashed(i, 9)).collect();
    for (be, b) in [(&be_replay, &br), (&be_static, &bs)] {
        be.upload(b.3.as_ref(), &bytes_from_f32(&qw_data)).unwrap();
        be.upload(b.9.as_ref(), &bytes_from_f16(&ik_data)).unwrap();
    }

    fn make_bindings<'a>(
        ids: &[infr_core::TensorId],
        b: &'a [Box<dyn infr_core::backend::Buffer>],
    ) -> Bindings<'a> {
        let mut bind = Bindings::new();
        for (&id, buf) in ids.iter().zip(b.iter()) {
            bind.bind(id, buf.as_ref());
        }
        bind
    }
    let ids = [
        q_in,
        k_in,
        v_in,
        qw,
        pos_t,
        kc,
        vc,
        attn_dst,
        iq,
        ik,
        iw,
        lidx_dst,
        lidx_mask,
        cand_src_dst,
        cand_blocks,
        cand_cons_dst,
    ];
    let br_slice = [
        br.0, br.1, br.2, br.3, br.4, br.5, br.6, br.7, br.8, br.9, br.10, br.11, br.12, br.13,
        br.14, br.15,
    ];
    let bs_slice = [
        bs.0, bs.1, bs.2, bs.3, bs.4, bs.5, bs.6, bs.7, bs.8, bs.9, bs.10, bs.11, bs.12, bs.13,
        bs.14, bs.15,
    ];
    let bind_r = make_bindings(&ids, &br_slice);
    let bind_s = make_bindings(&ids, &bs_slice);

    for step in [0u32, 3, 7, 15] {
        let qv: Vec<f32> = (0..nh * hd).map(|i| hashed(i, 10 + step as u64)).collect();
        let kv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 20 + step as u64)).collect();
        let vv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 30 + step as u64)).collect();
        let iqv: Vec<f32> = (0..idx_nh * idx_hd)
            .map(|i| hashed(i, 40 + step as u64))
            .collect();
        let iwv: Vec<f32> = (0..idx_nh)
            .map(|i| 0.5 + hashed(i, 50 + step as u64))
            .collect();
        for (be, b) in [(&be_replay, &br_slice), (&be_static, &bs_slice)] {
            be.upload(b[0].as_ref(), &bytes_from_f32(&qv)).unwrap();
            be.upload(b[1].as_ref(), &bytes_from_f32(&kv)).unwrap();
            be.upload(b[2].as_ref(), &bytes_from_f32(&vv)).unwrap();
            be.upload(b[4].as_ref(), &step.to_le_bytes()).unwrap();
            be.upload(b[8].as_ref(), &bytes_from_f32(&iqv)).unwrap();
            be.upload(b[10].as_ref(), &bytes_from_f32(&iwv)).unwrap();
        }
        let mut gs = g.clone();
        let eff_kv = (step + 1).max(cand_top_k * cand_block_size);
        for op in &mut gs.ops {
            match op {
                Op::WriteKv { pos, .. } => *pos = step,
                Op::Attention { pos, kv_len, .. } => {
                    *pos = step;
                    *kv_len = step + 1;
                }
                Op::LightningIndexer { pos, kv_len, .. }
                | Op::LightningIndexerCand { pos, kv_len, .. } => {
                    *pos = step;
                    *kv_len = eff_kv;
                }
                Op::TopkMask { pos, .. } => *pos = step,
                _ => {}
            }
        }
        let plan_s = be_static.compile(&gs).expect("compile static");
        be_replay
            .execute(plan_r.as_ref(), &bind_r)
            .expect("exec replay");
        be_static
            .execute(plan_s.as_ref(), &bind_s)
            .expect("exec static");

        let mut d_r = vec![0u8; top_k as usize * 4];
        let mut d_s = vec![0u8; top_k as usize * 4];
        be_replay.download(br_slice[11].as_ref(), &mut d_r).unwrap();
        be_static.download(bs_slice[11].as_ref(), &mut d_s).unwrap();
        assert_eq!(
            u32_from_bytes(&d_r),
            u32_from_bytes(&d_s),
            "LightningIndexer dst mismatch at step {step}"
        );

        let mut m_r = vec![0u8; cap_rows * 4];
        let mut m_s = vec![0u8; cap_rows * 4];
        be_replay.download(br_slice[12].as_ref(), &mut m_r).unwrap();
        be_static.download(bs_slice[12].as_ref(), &mut m_s).unwrap();
        assert_eq!(
            u32_from_bytes(&m_r),
            u32_from_bytes(&m_s),
            "LightningIndexer TopkMask mismatch at step {step}"
        );

        let mut cb_r = vec![0u8; cand_top_k as usize * 4];
        let mut cb_s = vec![0u8; cand_top_k as usize * 4];
        be_replay
            .download(br_slice[14].as_ref(), &mut cb_r)
            .unwrap();
        be_static
            .download(bs_slice[14].as_ref(), &mut cb_s)
            .unwrap();
        assert_eq!(
            u32_from_bytes(&cb_r),
            u32_from_bytes(&cb_s),
            "LightningIndexerCand cand_dst mismatch at step {step}"
        );

        let mut cc_r = vec![0u8; top_k as usize * 4];
        let mut cc_s = vec![0u8; top_k as usize * 4];
        be_replay
            .download(br_slice[15].as_ref(), &mut cc_r)
            .unwrap();
        be_static
            .download(bs_slice[15].as_ref(), &mut cc_s)
            .unwrap();
        assert_eq!(
            u32_from_bytes(&cc_r),
            u32_from_bytes(&cc_s),
            "LightningIndexerCand consumer dst mismatch at step {step}"
        );
    }
    assert_eq!(be_replay.decode_recordings() - rec_before, 1);
}

/// Pure-MSA decode graph (`Op::QkNormRope` + `Op::WriteKv` + `Op::MsaIndexer` + `Op::MsaAttention`,
/// with no `Op::Attention`) replays in one recording across decode positions and matches static.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn msa_indexer_and_attention_decode_replay_matches_static() {
    let Some(be_replay) = new_backend(true) else {
        return;
    };
    let Some(be_static) = new_backend(false) else {
        return;
    };
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let cap_rows = 32usize;
    let block_size = 4u32;
    let top_k = 2u32;
    let local_blocks = 1u32;

    let mut g = Graph::new();
    let q_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
    let k_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
    let v_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
    let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
    let pos_t = g.input(TensorDesc::new(vec![1], DType::I32));
    let kc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
    let vc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
    let idx_k = g.input(TensorDesc::new(vec![cap_rows, hd], DType::F16));
    let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F16));
    let ka = g.internal(TensorDesc::new(vec![1, nkv * hd], DType::F16));
    let blk_idx = g.output(TensorDesc::new(vec![1, nkv, top_k as usize], DType::I32));
    let msa_dst = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));

    g.push(Op::QkNormRope {
        x: q_in,
        weight: qw,
        positions: pos_t,
        dst: qa,
        rows: 1,
        n_head: nh as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::QkNormRope {
        x: k_in,
        weight: qw,
        positions: pos_t,
        dst: ka,
        rows: 1,
        n_head: nkv as u32,
        head_dim: hd as u32,
        rope_dim: hd as u32,
        theta: 1e6,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
        x_off: 0,
        x_head_stride: 0,
    });
    g.push(Op::WriteKv {
        src: ka,
        cache: kc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::WriteKv {
        src: v_in,
        cache: vc,
        rows: 1,
        row_stride: (nkv * hd) as u32,
        pos: 0,
        src_off: 0,
        src_stride: 0,
        bias: None,
    });
    g.push(Op::MsaIndexer {
        q: ka,
        k_cache: idx_k,
        dst: blk_idx,
        rows: 1,
        kv_len: cap_rows as u32,
        n_head: nkv as u32,
        head_dim: hd as u32,
        block_size,
        top_k,
        local_blocks,
        pos: 0,
    });
    g.push(Op::MsaAttention {
        q: qa,
        k_cache: kc,
        v_cache: vc,
        block_idx: blk_idx,
        dst: msa_dst,
        rows: 1,
        kv_len: cap_rows as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        block_size,
        top_k,
        pos: 0,
    });

    let rec_before = be_replay.decode_recordings();
    let plan_r = be_replay.compile(&g).expect("compile replay");

    let alloc_all = |be: &VulkanBackend| {
        (
            be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap(),
            be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap(),
            be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap(),
            be.alloc(hd * 4, BufferUsage::Weights).unwrap(),
            be.alloc(4, BufferUsage::Staging).unwrap(),
            be.alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
                .unwrap(),
            be.alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
                .unwrap(),
            be.alloc(cap_rows * hd * 2, BufferUsage::KvCache).unwrap(),
            be.alloc(nkv * top_k as usize * 4, BufferUsage::Readback)
                .unwrap(),
            be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap(),
        )
    };
    let br = alloc_all(&be_replay);
    let bs = alloc_all(&be_static);

    let qw_data: Vec<f32> = (0..hd).map(|i| 1.0 + 0.1 * hashed(i, 19)).collect();
    let ik_data: Vec<f32> = (0..cap_rows * hd).map(|i| hashed(i, 23)).collect();
    for (be, b) in [(&be_replay, &br), (&be_static, &bs)] {
        be.upload(b.3.as_ref(), &bytes_from_f32(&qw_data)).unwrap();
        be.upload(b.7.as_ref(), &bytes_from_f16(&ik_data)).unwrap();
    }

    let mut bind_r = Bindings::new();
    bind_r.bind(q_in, br.0.as_ref());
    bind_r.bind(k_in, br.1.as_ref());
    bind_r.bind(v_in, br.2.as_ref());
    bind_r.bind(qw, br.3.as_ref());
    bind_r.bind(pos_t, br.4.as_ref());
    bind_r.bind(kc, br.5.as_ref());
    bind_r.bind(vc, br.6.as_ref());
    bind_r.bind(idx_k, br.7.as_ref());
    bind_r.bind(blk_idx, br.8.as_ref());
    bind_r.bind(msa_dst, br.9.as_ref());

    let mut bind_s = Bindings::new();
    bind_s.bind(q_in, bs.0.as_ref());
    bind_s.bind(k_in, bs.1.as_ref());
    bind_s.bind(v_in, bs.2.as_ref());
    bind_s.bind(qw, bs.3.as_ref());
    bind_s.bind(pos_t, bs.4.as_ref());
    bind_s.bind(kc, bs.5.as_ref());
    bind_s.bind(vc, bs.6.as_ref());
    bind_s.bind(idx_k, bs.7.as_ref());
    bind_s.bind(blk_idx, bs.8.as_ref());
    bind_s.bind(msa_dst, bs.9.as_ref());

    for step in 0u32..10 {
        let qv: Vec<f32> = (0..nh * hd).map(|i| hashed(i, 60 + step as u64)).collect();
        let kv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 70 + step as u64)).collect();
        let vv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 80 + step as u64)).collect();
        for (be, b) in [(&be_replay, &br), (&be_static, &bs)] {
            be.upload(b.0.as_ref(), &bytes_from_f32(&qv)).unwrap();
            be.upload(b.1.as_ref(), &bytes_from_f32(&kv)).unwrap();
            be.upload(b.2.as_ref(), &bytes_from_f32(&vv)).unwrap();
            be.upload(b.4.as_ref(), &step.to_le_bytes()).unwrap();
        }
        let mut gs = g.clone();
        let eff_idx_kv = (step + 1).max(top_k * block_size);
        for op in &mut gs.ops {
            match op {
                Op::WriteKv { pos, .. } => *pos = step,
                Op::MsaIndexer { pos, kv_len, .. } | Op::MsaAttention { pos, kv_len, .. } => {
                    *pos = step;
                    *kv_len = eff_idx_kv;
                }
                _ => {}
            }
        }
        let plan_s = be_static.compile(&gs).expect("compile static");
        be_replay
            .execute(plan_r.as_ref(), &bind_r)
            .expect("exec replay");
        be_static
            .execute(plan_s.as_ref(), &bind_s)
            .expect("exec static");

        let mut bi_r = vec![0u8; nkv * top_k as usize * 4];
        let mut bi_s = vec![0u8; nkv * top_k as usize * 4];
        be_replay.download(br.8.as_ref(), &mut bi_r).unwrap();
        be_static.download(bs.8.as_ref(), &mut bi_s).unwrap();
        assert_eq!(
            u32_from_bytes(&bi_r),
            u32_from_bytes(&bi_s),
            "MsaIndexer block_idx mismatch at step {step}"
        );

        let mut o_r = vec![0u8; nh * hd * 4];
        let mut o_s = vec![0u8; nh * hd * 4];
        be_replay.download(br.9.as_ref(), &mut o_r).unwrap();
        be_static.download(bs.9.as_ref(), &mut o_s).unwrap();
        let diff = max_abs_diff(&f32_from_bytes(&o_r), &f32_from_bytes(&o_s));
        assert!(
            diff < 1e-5,
            "MsaAttention replay mismatch at step {step}: {diff}"
        );
    }
    assert_eq!(be_replay.decode_recordings() - rec_before, 1);
}

/// `Op::IndexPool` + `Op::IndexPoolSelect` (plain and `tail_idxs`) replay in one recording across
/// consecutive decode positions and match static bit-for-bit.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn index_pool_and_select_decode_replay_matches_static() {
    let Some(be_replay) = new_backend(true) else {
        return;
    };
    let Some(be_static) = new_backend(false) else {
        return;
    };
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 64usize;
    let cap_rows = 16usize;
    let n_pool = 4u32;
    let kpool = 4u32;
    let n_embd = 32u32;
    let p_nh = 2u32;
    let n_top_pool = 2u32;

    for with_tail in [false, true] {
        let mut g = Graph::new();
        let q_in = g.input(TensorDesc::new(vec![1, nh * hd], DType::F32));
        let k_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
        let v_in = g.input(TensorDesc::new(vec![1, nkv * hd], DType::F32));
        let qw = g.weight(TensorDesc::new(vec![hd], DType::F32));
        let pos_t = g.input(TensorDesc::new(vec![1], DType::I32));
        let kc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
        let vc = g.input(TensorDesc::new(vec![cap_rows, nkv * hd], DType::F16));
        let qa = g.internal(TensorDesc::new(vec![1, nh * hd], DType::F16));
        let ka = g.internal(TensorDesc::new(vec![1, nkv * hd], DType::F16));
        let attn_dst = g.output(TensorDesc::new(vec![1, nh * hd], DType::F32));

        let pk_cache = g.input(TensorDesc::new(
            vec![cap_rows, 2 * n_embd as usize],
            DType::F16,
        ));
        let pool_idxs = g.input(TensorDesc::new(
            vec![n_pool as usize, kpool as usize],
            DType::I32,
        ));
        let ape = g.input(TensorDesc::new(
            vec![kpool as usize, n_embd as usize],
            DType::F32,
        ));
        let k_pooled = g.internal(TensorDesc::new(
            vec![n_pool as usize, n_embd as usize],
            DType::F32,
        ));
        let pq = g.input(TensorDesc::new(
            vec![1, (p_nh * n_embd) as usize],
            DType::F32,
        ));
        let pw = g.input(TensorDesc::new(vec![1, p_nh as usize], DType::F32));
        let pmask = g.input(TensorDesc::new(vec![1, n_pool as usize], DType::F32));
        let tail_t =
            with_tail.then(|| g.input(TensorDesc::new(vec![1, kpool as usize], DType::I32)));
        let sel_dst = g.output(TensorDesc::new(vec![1, cap_rows], DType::F32));

        g.push(Op::QkNormRope {
            x: q_in,
            weight: qw,
            positions: pos_t,
            dst: qa,
            rows: 1,
            n_head: nh as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::QkNormRope {
            x: k_in,
            weight: qw,
            positions: pos_t,
            dst: ka,
            rows: 1,
            n_head: nkv as u32,
            head_dim: hd as u32,
            rope_dim: hd as u32,
            theta: 1e6,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            x_head_stride: 0,
        });
        g.push(Op::WriteKv {
            src: ka,
            cache: kc,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: v_in,
            cache: vc,
            rows: 1,
            row_stride: (nkv * hd) as u32,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g.push(Op::Attention {
            q: qa,
            k_cache: kc,
            v_cache: vc,
            dst: attn_dst,
            rows: 1,
            kv_len: 1,
            n_head: nh as u32,
            n_kv: nkv as u32,
            head_dim: hd as u32,
            scale: 1.0 / (hd as f32).sqrt(),
            mask: AttnMask::Causal,
            pos: 0,
            sinks: None,
            key_bias: None,
            comp: None,
        });
        g.push(Op::IndexPool {
            k_cache: pk_cache,
            pool_idxs,
            ape,
            dst: k_pooled,
            n_pool,
            kpool,
            n_embd,
        });
        g.push(Op::IndexPoolSelect {
            q: pq,
            k_pooled,
            weights: pw,
            pool_mask: pmask,
            pool_idxs,
            tail_idxs: tail_t,
            dst: sel_dst,
            rows: 1,
            kv_len: cap_rows as u32,
            n_pool,
            kpool,
            n_head: p_nh,
            head_dim: n_embd,
            n_top_pool,
            scale: 1.0 / ((p_nh * n_embd) as f32).sqrt(),
            pos: 0,
        });

        let rec_before = be_replay.decode_recordings();
        let plan_r = be_replay.compile(&g).expect("compile replay");

        let alloc_all = |be: &VulkanBackend| {
            (
                be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap(),
                be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap(),
                be.alloc(nkv * hd * 4, BufferUsage::Activations).unwrap(),
                be.alloc(hd * 4, BufferUsage::Weights).unwrap(),
                be.alloc(4, BufferUsage::Staging).unwrap(),
                be.alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
                    .unwrap(),
                be.alloc(cap_rows * nkv * hd * 2, BufferUsage::KvCache)
                    .unwrap(),
                be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap(),
                be.alloc(cap_rows * 2 * n_embd as usize * 2, BufferUsage::KvCache)
                    .unwrap(),
                be.alloc((n_pool * kpool) as usize * 4, BufferUsage::Activations)
                    .unwrap(),
                be.alloc((kpool * n_embd) as usize * 4, BufferUsage::Activations)
                    .unwrap(),
                be.alloc((p_nh * n_embd) as usize * 4, BufferUsage::Activations)
                    .unwrap(),
                be.alloc(p_nh as usize * 4, BufferUsage::Activations)
                    .unwrap(),
                be.alloc(n_pool as usize * 4, BufferUsage::Activations)
                    .unwrap(),
                with_tail.then(|| {
                    be.alloc(kpool as usize * 4, BufferUsage::Activations)
                        .unwrap()
                }),
                be.alloc(cap_rows * 4, BufferUsage::Readback).unwrap(),
            )
        };
        let br = alloc_all(&be_replay);
        let bs = alloc_all(&be_static);

        let qw_data: Vec<f32> = (0..hd).map(|i| 1.0 + 0.1 * hashed(i, 31)).collect();
        let pk_data: Vec<f32> = (0..cap_rows * 2 * n_embd as usize)
            .map(|i| hashed(i, 37))
            .collect();
        let pidx_data: Vec<u32> = (0..(n_pool * kpool)).collect();
        let ape_data: Vec<f32> = (0..(kpool * n_embd) as usize)
            .map(|i| hashed(i, 41))
            .collect();
        let pmask_data = vec![0.0f32; n_pool as usize];
        let tail_data: Vec<u32> = vec![0, 5, 9, 13];

        for (be, b) in [(&be_replay, &br), (&be_static, &bs)] {
            be.upload(b.3.as_ref(), &bytes_from_f32(&qw_data)).unwrap();
            be.upload(b.8.as_ref(), &bytes_from_f16(&pk_data)).unwrap();
            be.upload(b.9.as_ref(), &bytes_from_u32(&pidx_data))
                .unwrap();
            be.upload(b.10.as_ref(), &bytes_from_f32(&ape_data))
                .unwrap();
            be.upload(b.13.as_ref(), &bytes_from_f32(&pmask_data))
                .unwrap();
            if let Some(tb) = b.14.as_ref() {
                be.upload(tb.as_ref(), &bytes_from_u32(&tail_data)).unwrap();
            }
        }

        let mut bind_r = Bindings::new();
        bind_r.bind(q_in, br.0.as_ref());
        bind_r.bind(k_in, br.1.as_ref());
        bind_r.bind(v_in, br.2.as_ref());
        bind_r.bind(qw, br.3.as_ref());
        bind_r.bind(pos_t, br.4.as_ref());
        bind_r.bind(kc, br.5.as_ref());
        bind_r.bind(vc, br.6.as_ref());
        bind_r.bind(attn_dst, br.7.as_ref());
        bind_r.bind(pk_cache, br.8.as_ref());
        bind_r.bind(pool_idxs, br.9.as_ref());
        bind_r.bind(ape, br.10.as_ref());
        bind_r.bind(pq, br.11.as_ref());
        bind_r.bind(pw, br.12.as_ref());
        bind_r.bind(pmask, br.13.as_ref());
        if let (Some(tt), Some(tb)) = (tail_t, br.14.as_ref()) {
            bind_r.bind(tt, tb.as_ref());
        }
        bind_r.bind(sel_dst, br.15.as_ref());

        let mut bind_s = Bindings::new();
        bind_s.bind(q_in, bs.0.as_ref());
        bind_s.bind(k_in, bs.1.as_ref());
        bind_s.bind(v_in, bs.2.as_ref());
        bind_s.bind(qw, bs.3.as_ref());
        bind_s.bind(pos_t, bs.4.as_ref());
        bind_s.bind(kc, bs.5.as_ref());
        bind_s.bind(vc, bs.6.as_ref());
        bind_s.bind(attn_dst, bs.7.as_ref());
        bind_s.bind(pk_cache, bs.8.as_ref());
        bind_s.bind(pool_idxs, bs.9.as_ref());
        bind_s.bind(ape, bs.10.as_ref());
        bind_s.bind(pq, bs.11.as_ref());
        bind_s.bind(pw, bs.12.as_ref());
        bind_s.bind(pmask, bs.13.as_ref());
        if let (Some(tt), Some(tb)) = (tail_t, bs.14.as_ref()) {
            bind_s.bind(tt, tb.as_ref());
        }
        bind_s.bind(sel_dst, bs.15.as_ref());

        for step in [0u32, 4, 8, 12] {
            let qv: Vec<f32> = (0..nh * hd).map(|i| hashed(i, 90 + step as u64)).collect();
            let kv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 95 + step as u64)).collect();
            let vv: Vec<f32> = (0..nkv * hd).map(|i| hashed(i, 99 + step as u64)).collect();
            let pqv: Vec<f32> = (0..(p_nh * n_embd) as usize)
                .map(|i| hashed(i, 110 + step as u64))
                .collect();
            let pwv: Vec<f32> = (0..p_nh as usize)
                .map(|i| 0.5 + hashed(i, 120 + step as u64))
                .collect();
            for (be, b) in [(&be_replay, &br), (&be_static, &bs)] {
                be.upload(b.0.as_ref(), &bytes_from_f32(&qv)).unwrap();
                be.upload(b.1.as_ref(), &bytes_from_f32(&kv)).unwrap();
                be.upload(b.2.as_ref(), &bytes_from_f32(&vv)).unwrap();
                be.upload(b.4.as_ref(), &step.to_le_bytes()).unwrap();
                be.upload(b.11.as_ref(), &bytes_from_f32(&pqv)).unwrap();
                be.upload(b.12.as_ref(), &bytes_from_f32(&pwv)).unwrap();
            }
            let mut gs = g.clone();
            for op in &mut gs.ops {
                match op {
                    Op::WriteKv { pos, .. } | Op::IndexPoolSelect { pos, .. } => *pos = step,
                    Op::Attention { pos, kv_len, .. } => {
                        *pos = step;
                        *kv_len = step + 1;
                    }
                    _ => {}
                }
            }
            let plan_s = be_static.compile(&gs).expect("compile static");
            be_replay
                .execute(plan_r.as_ref(), &bind_r)
                .expect("exec replay");
            be_static
                .execute(plan_s.as_ref(), &bind_s)
                .expect("exec static");

            let mut out_r = vec![0u8; cap_rows * 4];
            let mut out_s = vec![0u8; cap_rows * 4];
            be_replay.download(br.15.as_ref(), &mut out_r).unwrap();
            be_static.download(bs.15.as_ref(), &mut out_s).unwrap();
            assert_eq!(
                u32_from_bytes(&out_r),
                u32_from_bytes(&out_s),
                "IndexPoolSelect (tail={with_tail}) mismatch at step {step}"
            );
        }
        assert_eq!(be_replay.decode_recordings() - rec_before, 1);
    }
}

/// `Op::MoeRoute { dst_scores: Some(_) }` emits exact per-expert selection scores (matching CPU
/// `router_probs` + `selection_scores`) across all 4 `MoeGating` modes, optional `router_b`,
/// optional `exp_probs_b`, and group-limited routing (`-inf` for dropped groups).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_route_dst_scores_matches_cpu_reference() {
    let Some(be) = new_backend(false) else {
        return;
    };
    let rows = 3usize;
    let ne = 64usize;
    let n_expert = 16usize;
    let n_used = 4usize;

    let router: Vec<f32> = (0..n_expert * ne).map(|i| hashed(i, 501)).collect();
    let x: Vec<f32> = (0..rows * ne).map(|i| hashed(i, 502)).collect();
    let rb_vals: Vec<f32> = (0..n_expert).map(|i| 0.2 * hashed(i, 503)).collect();
    let epb_vals: Vec<f32> = (0..n_expert).map(|i| 0.15 * hashed(i, 504)).collect();

    let cases = [
        (MoeGating::Softmax, false, false, 0u32, 0u32),
        (MoeGating::Softmax, true, true, 4u32, 2u32),
        (MoeGating::Sigmoid, false, true, 4u32, 2u32),
        (MoeGating::SqrtSoftplus, true, false, 0u32, 0u32),
        (MoeGating::SoftmaxWeight, true, true, 0u32, 0u32),
    ];

    let x_buf = be.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let r_buf = be.alloc(n_expert * ne * 4, BufferUsage::Weights).unwrap();
    let rb_buf = be.alloc(n_expert * 4, BufferUsage::Weights).unwrap();
    let epb_buf = be.alloc(n_expert * 4, BufferUsage::Weights).unwrap();
    let ids_buf = be.alloc(rows * n_used * 4, BufferUsage::Readback).unwrap();
    let scores_buf = be
        .alloc(rows * n_expert * 4, BufferUsage::Readback)
        .unwrap();
    be.upload(x_buf.as_ref(), &bytes_from_f32(&x)).unwrap();
    be.upload(r_buf.as_ref(), &bytes_from_f32(&router)).unwrap();
    be.upload(rb_buf.as_ref(), &bytes_from_f32(&rb_vals))
        .unwrap();
    be.upload(epb_buf.as_ref(), &bytes_from_f32(&epb_vals))
        .unwrap();

    for (gating, use_rb, use_epb, ng, ng_used) in cases {
        let mut g = Graph::new();
        let x_t = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let r_t = g.weight(TensorDesc::new(vec![n_expert, ne], DType::F32));
        let rb_t = use_rb.then(|| g.weight(TensorDesc::new(vec![n_expert], DType::F32)));
        let epb_t = use_epb.then(|| g.weight(TensorDesc::new(vec![n_expert], DType::F32)));
        let dst_ids = g.output(TensorDesc::new(vec![rows, n_used], DType::F32));
        let dst_scores = g.output(TensorDesc::new(vec![rows, n_expert], DType::F32));
        g.push(Op::MoeRoute {
            router_x: x_t,
            router: r_t,
            exp_probs_b: epb_t,
            router_b: rb_t,
            dst_ids,
            dst_scores: Some(dst_scores),
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            gating,
            n_expert_groups: ng,
            n_expert_groups_used: ng_used,
        });
        let plan = be.compile(&g).expect("compile MoeRoute");
        let mut bind = Bindings::new();
        bind.bind(x_t, x_buf.as_ref());
        bind.bind(r_t, r_buf.as_ref());
        if let Some(t) = rb_t {
            bind.bind(t, rb_buf.as_ref());
        }
        if let Some(t) = epb_t {
            bind.bind(t, epb_buf.as_ref());
        }
        bind.bind(dst_ids, ids_buf.as_ref());
        bind.bind(dst_scores, scores_buf.as_ref());
        be.execute(plan.as_ref(), &bind).expect("execute MoeRoute");

        let mut got_ids_b = vec![0u8; rows * n_used * 4];
        let mut got_sc_b = vec![0u8; rows * n_expert * 4];
        be.download(ids_buf.as_ref(), &mut got_ids_b).unwrap();
        be.download(scores_buf.as_ref(), &mut got_sc_b).unwrap();
        let got_ids = u32_from_bytes(&got_ids_b);
        let got_sc = f32_from_bytes(&got_sc_b);

        for r in 0..rows {
            let mut logits: Vec<f32> = (0..n_expert)
                .map(|e| {
                    let mut s = 0.0f64;
                    for k in 0..ne {
                        s += f64::from(x[r * ne + k]) * f64::from(router[e * ne + k]);
                    }
                    s as f32 + if use_rb { rb_vals[e] } else { 0.0 }
                })
                .collect();
            let probs: Vec<f32> = match gating {
                MoeGating::Softmax => {
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
                    let sm: f32 = exps.iter().sum();
                    exps.into_iter().map(|v| v / sm).collect()
                }
                MoeGating::Sigmoid => logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
                MoeGating::SqrtSoftplus => logits
                    .iter()
                    .map(|&v| {
                        let sp = if v > 20.0 { v } else { (1.0 + v.exp()).ln() };
                        sp.max(0.0).sqrt()
                    })
                    .collect(),
                MoeGating::SoftmaxWeight => std::mem::take(&mut logits),
            };
            let mut want_sc: Vec<f32> = probs
                .iter()
                .enumerate()
                .map(|(e, &p)| p + if use_epb { epb_vals[e] } else { 0.0 })
                .collect();
            if ng > 1 && ng_used > 0 {
                let n_per = n_expert / ng as usize;
                let mut gscores = vec![f32::NEG_INFINITY; ng as usize];
                for grp in 0..ng as usize {
                    let mut b0 = f32::NEG_INFINITY;
                    let mut b1 = f32::NEG_INFINITY;
                    for &s in &want_sc[grp * n_per..(grp + 1) * n_per] {
                        if s > b0 {
                            b1 = b0;
                            b0 = s;
                        } else if s > b1 {
                            b1 = s;
                        }
                    }
                    gscores[grp] = b0 + b1;
                }
                let mut order: Vec<usize> = (0..ng as usize).collect();
                order.sort_by(|&a, &b| gscores[b].total_cmp(&gscores[a]));
                let mut chosen = vec![false; ng as usize];
                for &grp in order.iter().take(ng_used as usize) {
                    chosen[grp] = true;
                }
                for grp in 0..ng as usize {
                    if !chosen[grp] {
                        for s in &mut want_sc[grp * n_per..(grp + 1) * n_per] {
                            *s = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| want_sc[b].total_cmp(&want_sc[a]));
            let want_ids: Vec<u32> = idx.into_iter().take(n_used).map(|e| e as u32).collect();
            assert_eq!(
                &got_ids[r * n_used..(r + 1) * n_used],
                &want_ids[..],
                "MoeRoute ids mismatch for {gating:?} rb={use_rb} epb={use_epb} ng={ng}"
            );
            for e in 0..n_expert {
                let g_v = got_sc[r * n_expert + e];
                let w_v = want_sc[e];
                if w_v == f32::NEG_INFINITY {
                    assert!(
                        g_v.is_infinite() && g_v.is_sign_negative(),
                        "expected -inf for dropped group expert {e}, got {g_v}"
                    );
                } else {
                    assert!(
                        (g_v - w_v).abs() < 1e-5,
                        "MoeRoute score mismatch for {gating:?} row={r} e={e}: got {g_v}, want {w_v}"
                    );
                }
            }
        }
    }
    let _ = Arc::new(be);
}
