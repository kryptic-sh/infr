#![cfg(not(target_os = "macos"))]
//! Live Vulkan GPU parity tests for three-step `Op::Mla` lowering (`mla.route=three_step`):
//! batched multi-head `Q8_0` absorb + query RoPE, absorbed-query `mla.comp` core, and batched
//! multi-head `Q8_0` project. Includes planted transposed-matrix fault checks confirming that
//! transposing `wk_b` or `wv_b` fails parity loudly.

use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_core::config::Config;
use infr_core::graph::{AttnMask, Graph, Op};
use infr_core::tensor::{TensorDesc, TensorId};
use infr_vulkan::VulkanBackend;
use std::sync::Arc;

/// Deterministic LCG producing values in `[-scale, scale)`.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() & 0xFF_FFFF) as f32 / (1u32 << 24) as f32;
        (2.0 * u - 1.0) * scale
    }
}

/// Quantize `f32` values (length a multiple of 32) to raw `Q8_0` GGUF blocks (34 bytes / 32 elems).
fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(32));
    let mut out = Vec::with_capacity(src.len() / 32 * 34);
    for blk in src.as_chunks::<32>().0 {
        let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let d = amax / 127.0;
        let d16 = half::f16::from_f32(d);
        let d_eff = d16.to_f32();
        let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        out.extend_from_slice(&d16.to_le_bytes());
        for &x in blk {
            let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Transpose each head's `[n, k]` row-major matrix to `[k, n]` row-major (for square `n == k`,
/// produces a valid-sized buffer with transposed orientation — the classic porting fault).
fn transpose_per_head(src: &[f32], n_head: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    for h in 0..n_head {
        let base = h * n * k;
        for row in 0..n {
            for col in 0..k {
                out[base + col * n + row] = src[base + row * k + col];
            }
        }
    }
    out
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (num, den) = got
        .iter()
        .zip(want)
        .fold((0.0f64, 0.0f64), |(e, m), (&g, &w)| {
            let diff = f64::from(g) - f64::from(w);
            (e + diff * diff, m + f64::from(w) * f64::from(w))
        });
    assert!(den > 0.0, "reference output is all-zero");
    (num / den).sqrt()
}

fn vulkan_with_tune(pairs: &[(&str, &str)]) -> Option<VulkanBackend> {
    let mut cfg = Config::default();
    for &(k, v) in pairs {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    let be = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg)))?;
    if !be.capabilities().f16_coopmat() {
        infr_testkit::note_skip(&"no 16x16x16 f16 coopmat on this device");
        return None;
    }
    if be.capabilities().subgroup_min > 32 || 32 > be.capabilities().subgroup_max {
        infr_testkit::note_skip(&"device cannot pin subgroup size 32");
        return None;
    }
    Some(be)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn batched_heads_q8_absorb_matches_host_and_catches_transposed_wk() {
    let Some(be) = vulkan_with_tune(&[]) else {
        return;
    };
    let mut rng = Lcg::new(0xA850_0001);
    let n_head = 6usize;
    let qk_nope = 64usize;
    let qk_rope = 32usize;
    let q_head_dim = qk_nope + qk_rope;
    // Non-multiple of BN=128 to exercise the `col < pc.n` guard as well as multi-tile N.
    let kv_lora = 160usize;
    let key_len = kv_lora + qk_rope;

    let wk_raw: Vec<f32> = (0..n_head * kv_lora * qk_nope)
        .map(|_| rng.uniform(0.5))
        .collect();
    let wk_q8 = quantize_q8_0(&wk_raw);
    let wk_f32 = infr_gguf::dequant::dequant_block(DType::Q8_0, &wk_q8).unwrap();
    let wk_buf = be.alloc(wk_q8.len(), BufferUsage::Weights).unwrap();
    be.upload(wk_buf.as_ref(), &wk_q8).unwrap();

    for rows in [7usize, 25, 73] {
        let q: Vec<f32> = (0..rows * n_head * q_head_dim)
            .map(|_| rng.uniform(1.5))
            .collect();
        let q_buf = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(q_buf.as_ref(), bytemuck::cast_slice(&q)).unwrap();

        let q_abs_len = rows * n_head * key_len;
        let q_abs_buf = be.alloc(q_abs_len * 4, BufferUsage::Activations).unwrap();
        // Sentinel fill in rotary tail to confirm absorb never writes past kv_lora.
        let sentinel = vec![42.0f32; q_abs_len];
        be.upload(q_abs_buf.as_ref(), bytemuck::cast_slice(&sentinel))
            .unwrap();

        let rec = be.recorder().unwrap();
        rec.matmul_native_q8_batched_heads(
            q_buf.as_ref(),
            wk_buf.as_ref(),
            q_abs_buf.as_ref(),
            rows as u32,
            n_head as u32,
            kv_lora as u32,
            qk_nope as u32,
            (n_head * q_head_dim) as u32,
            q_head_dim as u32,
            (n_head * key_len) as u32,
            key_len as u32,
        );
        rec.finish().unwrap();

        let mut got_bytes = vec![0u8; q_abs_len * 4];
        be.download(q_abs_buf.as_ref(), &mut got_bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&got_bytes);

        let mut got_nope = Vec::with_capacity(rows * n_head * kv_lora);
        let mut want_nope = Vec::with_capacity(rows * n_head * kv_lora);
        for tok in 0..rows {
            for h in 0..n_head {
                let q_off = (tok * n_head + h) * q_head_dim;
                let dst_off = (tok * n_head + h) * key_len;
                for j in 0..kv_lora {
                    let wk_base = (h * kv_lora + j) * qk_nope;
                    let s: f64 = (0..qk_nope)
                        .map(|i| f64::from(q[q_off + i]) * f64::from(wk_f32[wk_base + i]))
                        .sum();
                    got_nope.push(got[dst_off + j]);
                    want_nope.push(s as f32);
                }
                for d in 0..qk_rope {
                    assert_eq!(
                        got[dst_off + kv_lora + d],
                        42.0,
                        "absorb overwrote rotary tail at tok={tok} h={h} d={d}"
                    );
                }
            }
        }
        let err = rel_l2(&got_nope, &want_nope);
        assert!(
            err < 2e-3,
            "absorb rows={rows}: relative L2 error {err:e} exceeds 2e-3"
        );
    }

    // Planted transposed-matrix fault: square 128x128 wk_b transposed per head must fail loudly.
    let (rows, dim) = (17usize, 128usize);
    let q: Vec<f32> = (0..rows * n_head * dim).map(|_| rng.uniform(1.5)).collect();
    let wk_sq_raw: Vec<f32> = (0..n_head * dim * dim).map(|_| rng.uniform(0.5)).collect();
    let wk_sq_t_raw = transpose_per_head(&wk_sq_raw, n_head, dim, dim);
    let wk_sq_q8 = quantize_q8_0(&wk_sq_raw);
    let wk_sq_f32 = infr_gguf::dequant::dequant_block(DType::Q8_0, &wk_sq_q8).unwrap();
    let wk_sq_t_q8 = quantize_q8_0(&wk_sq_t_raw);

    let q_buf = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(q_buf.as_ref(), bytemuck::cast_slice(&q)).unwrap();
    let wt_buf = be.alloc(wk_sq_t_q8.len(), BufferUsage::Weights).unwrap();
    be.upload(wt_buf.as_ref(), &wk_sq_t_q8).unwrap();
    let out_buf = be.alloc(q.len() * 4, BufferUsage::Activations).unwrap();

    let rec = be.recorder().unwrap();
    rec.matmul_native_q8_batched_heads(
        q_buf.as_ref(),
        wt_buf.as_ref(),
        out_buf.as_ref(),
        rows as u32,
        n_head as u32,
        dim as u32,
        dim as u32,
        (n_head * dim) as u32,
        dim as u32,
        (n_head * dim) as u32,
        dim as u32,
    );
    rec.finish().unwrap();

    let mut got_bytes = vec![0u8; q.len() * 4];
    be.download(out_buf.as_ref(), &mut got_bytes).unwrap();
    let got: &[f32] = bytemuck::cast_slice(&got_bytes);
    let mut want = vec![0.0f32; q.len()];
    for tok in 0..rows {
        for h in 0..n_head {
            let off = (tok * n_head + h) * dim;
            for j in 0..dim {
                let s: f64 = (0..dim)
                    .map(|i| f64::from(q[off + i]) * f64::from(wk_sq_f32[(h * dim + j) * dim + i]))
                    .sum();
                want[off + j] = s as f32;
            }
        }
    }
    let fault_err = rel_l2(got, &want);
    assert!(
        fault_err > 0.5,
        "planted transposed wk_b fault was not caught: rel_l2={fault_err:e}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn batched_heads_q8_project_matches_host_and_catches_transposed_wv() {
    let Some(be) = vulkan_with_tune(&[]) else {
        return;
    };
    let mut rng = Lcg::new(0x9007_0002);
    let n_head = 6usize;
    let kv_lora = 128usize;

    for v_head_dim in [96usize, 128] {
        let wv_raw: Vec<f32> = (0..n_head * v_head_dim * kv_lora)
            .map(|_| rng.uniform(0.5))
            .collect();
        let wv_q8 = quantize_q8_0(&wv_raw);
        let wv_f32 = infr_gguf::dequant::dequant_block(DType::Q8_0, &wv_q8).unwrap();
        let wv_buf = be.alloc(wv_q8.len(), BufferUsage::Weights).unwrap();
        be.upload(wv_buf.as_ref(), &wv_q8).unwrap();

        for rows in [7usize, 25, 73] {
            let lat: Vec<f32> = (0..rows * n_head * kv_lora)
                .map(|_| rng.uniform(1.5))
                .collect();
            let lat_buf = be.alloc(lat.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(lat_buf.as_ref(), bytemuck::cast_slice(&lat))
                .unwrap();
            let dst_len = rows * n_head * v_head_dim;
            let dst_buf = be.alloc(dst_len * 4, BufferUsage::Activations).unwrap();

            let rec = be.recorder().unwrap();
            rec.matmul_native_q8_batched_heads(
                lat_buf.as_ref(),
                wv_buf.as_ref(),
                dst_buf.as_ref(),
                rows as u32,
                n_head as u32,
                v_head_dim as u32,
                kv_lora as u32,
                (n_head * kv_lora) as u32,
                kv_lora as u32,
                (n_head * v_head_dim) as u32,
                v_head_dim as u32,
            );
            rec.finish().unwrap();

            let mut got_bytes = vec![0u8; dst_len * 4];
            be.download(dst_buf.as_ref(), &mut got_bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&got_bytes);

            let mut want = vec![0.0f32; dst_len];
            for tok in 0..rows {
                for h in 0..n_head {
                    let lat_off = (tok * n_head + h) * kv_lora;
                    let dst_off = (tok * n_head + h) * v_head_dim;
                    for d in 0..v_head_dim {
                        let wv_base = (h * v_head_dim + d) * kv_lora;
                        let s: f64 = (0..kv_lora)
                            .map(|i| f64::from(lat[lat_off + i]) * f64::from(wv_f32[wv_base + i]))
                            .sum();
                        want[dst_off + d] = s as f32;
                    }
                }
            }
            let err = rel_l2(got, &want);
            assert!(
                err < 2e-3,
                "project v_head_dim={v_head_dim} rows={rows}: rel_l2={err:e} exceeds 2e-3"
            );
        }

        // Planted transposed-matrix fault on square 128x128 wv_b.
        if v_head_dim == kv_lora {
            let rows = 19usize;
            let lat: Vec<f32> = (0..rows * n_head * kv_lora)
                .map(|_| rng.uniform(1.5))
                .collect();
            let wv_t_q8 = quantize_q8_0(&transpose_per_head(&wv_raw, n_head, v_head_dim, kv_lora));
            let lat_buf = be.alloc(lat.len() * 4, BufferUsage::Activations).unwrap();
            be.upload(lat_buf.as_ref(), bytemuck::cast_slice(&lat))
                .unwrap();
            let wv_t_buf = be.alloc(wv_t_q8.len(), BufferUsage::Weights).unwrap();
            be.upload(wv_t_buf.as_ref(), &wv_t_q8).unwrap();
            let dst_buf = be.alloc(lat.len() * 4, BufferUsage::Activations).unwrap();

            let rec = be.recorder().unwrap();
            rec.matmul_native_q8_batched_heads(
                lat_buf.as_ref(),
                wv_t_buf.as_ref(),
                dst_buf.as_ref(),
                rows as u32,
                n_head as u32,
                v_head_dim as u32,
                kv_lora as u32,
                (n_head * kv_lora) as u32,
                kv_lora as u32,
                (n_head * v_head_dim) as u32,
                v_head_dim as u32,
            );
            rec.finish().unwrap();

            let mut got_bytes = vec![0u8; lat.len() * 4];
            be.download(dst_buf.as_ref(), &mut got_bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&got_bytes);
            let mut want = vec![0.0f32; lat.len()];
            for tok in 0..rows {
                for h in 0..n_head {
                    let off = (tok * n_head + h) * kv_lora;
                    for d in 0..v_head_dim {
                        let wv_base = (h * v_head_dim + d) * kv_lora;
                        let s: f64 = (0..kv_lora)
                            .map(|i| f64::from(lat[off + i]) * f64::from(wv_f32[wv_base + i]))
                            .sum();
                        want[off + d] = s as f32;
                    }
                }
            }
            let fault_err = rel_l2(got, &want);
            assert!(
                fault_err > 0.5,
                "planted transposed wv_b fault was not caught: rel_l2={fault_err:e}"
            );
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "all Op::Mla parity case knobs in one helper"
)]
fn run_mla_pair(
    be_single: &VulkanBackend,
    be_three: &VulkanBackend,
    rows: usize,
    kv_len: usize,
    n_head: usize,
    qk_nope: usize,
    qk_rope: usize,
    kv_lora: usize,
    v_head_dim: usize,
    pos: usize,
    theta: f32,
    mask: AttnMask,
    use_ff: bool,
    use_bias: bool,
    use_sinks: bool,
    transpose_wk: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Lcg::new(
        0x51A0_0000
            ^ (rows as u64 * 131)
            ^ (kv_len as u64 * 17)
            ^ (n_head as u64 * 7)
            ^ u64::from(use_ff)
            ^ (u64::from(use_bias) << 1)
            ^ (u64::from(use_sinks) << 2),
    );
    let q_head_dim = qk_nope + qk_rope;
    let key_len = kv_lora + qk_rope;
    let out_len = rows * n_head * v_head_dim;

    let q: Vec<f32> = (0..rows * n_head * q_head_dim)
        .map(|_| rng.uniform(1.2))
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * key_len)
        .map(|_| half::f16::from_f32(rng.uniform(1.2)).to_f32())
        .collect();
    let wk_scale = 1.0 / (qk_nope as f32).sqrt();
    let wv_scale = 1.0 / (kv_lora as f32).sqrt();
    let wk_raw: Vec<f32> = (0..n_head * kv_lora * qk_nope)
        .map(|_| rng.uniform(wk_scale))
        .collect();
    let wv_raw: Vec<f32> = (0..n_head * v_head_dim * kv_lora)
        .map(|_| rng.uniform(wv_scale))
        .collect();

    let wk_q8 = quantize_q8_0(&wk_raw);
    let wv_q8 = quantize_q8_0(&wv_raw);
    let wk_f32 = infr_gguf::dequant::dequant_block(DType::Q8_0, &wk_q8).unwrap();
    let wv_f32 = infr_gguf::dequant::dequant_block(DType::Q8_0, &wv_q8).unwrap();
    let wk_q8_for_three = if transpose_wk {
        assert_eq!(kv_lora, qk_nope);
        quantize_q8_0(&transpose_per_head(&wk_raw, n_head, kv_lora, qk_nope))
    } else {
        wk_q8.clone()
    };

    let ff_data: Vec<f32> = (0..qk_rope / 2).map(|i| 1.0 + 0.1 * i as f32).collect();
    let bias_data: Vec<f32> = (0..rows * kv_len)
        .map(|i| if i % 5 == 0 { f32::NEG_INFINITY } else { 0.0 })
        .collect();
    let sinks_data: Vec<f32> = (0..n_head).map(|_| rng.uniform(1.0)).collect();

    let build_and_run = |be: &VulkanBackend, w_dt: DType, wk_bytes: &[u8], wv_bytes: &[u8]| {
        let mut g = Graph::new();
        let qt = g.input(TensorDesc::new(vec![q.len()], DType::F32));
        let kt = g.input(TensorDesc::new(vec![k_cache.len()], DType::F16));
        let wkt = g.weight(TensorDesc::new(vec![n_head * kv_lora * qk_nope], w_dt));
        let wvt = g.weight(TensorDesc::new(vec![n_head * v_head_dim * kv_lora], w_dt));
        let fft = use_ff.then(|| g.weight(TensorDesc::new(vec![ff_data.len()], DType::F32)));
        let biast = use_bias.then(|| g.input(TensorDesc::new(vec![bias_data.len()], DType::F32)));
        let sinkst =
            use_sinks.then(|| g.weight(TensorDesc::new(vec![sinks_data.len()], DType::F32)));
        let dst = g.output(TensorDesc::new(vec![out_len], DType::F32));
        g.push(Op::Mla {
            q: qt,
            k_cache: kt,
            wk_b: wkt,
            wv_b: wvt,
            dst,
            rows: rows as u32,
            kv_len: kv_len as u32,
            n_head: n_head as u32,
            q_head_dim: q_head_dim as u32,
            kv_lora_rank: kv_lora as u32,
            qk_nope_dim: qk_nope as u32,
            qk_rope_dim: qk_rope as u32,
            v_head_dim: v_head_dim as u32,
            scale: 1.0 / (q_head_dim as f32).sqrt(),
            mask,
            pos: pos as u32,
            theta,
            freq_factors: fft,
            key_bias: biast,
            sinks: sinkst,
        });
        let mut inputs: Vec<(TensorId, Vec<u8>)> = vec![
            (qt, infr_testkit::f32_bytes(&q)),
            (kt, infr_testkit::f16_bytes(&k_cache)),
            (wkt, wk_bytes.to_vec()),
            (wvt, wv_bytes.to_vec()),
        ];
        if let Some(id) = fft {
            inputs.push((id, infr_testkit::f32_bytes(&ff_data)));
        }
        if let Some(id) = biast {
            inputs.push((id, infr_testkit::f32_bytes(&bias_data)));
        }
        if let Some(id) = sinkst {
            inputs.push((id, infr_testkit::f32_bytes(&sinks_data)));
        }
        infr_testkit::run_graph(be, &g, &inputs, dst, out_len)
    };

    let want = build_and_run(
        be_single,
        DType::F32,
        &infr_testkit::f32_bytes(&wk_f32),
        &infr_testkit::f32_bytes(&wv_f32),
    );
    let got = build_and_run(be_three, DType::Q8_0, &wk_q8_for_three, &wv_q8);
    (got, want)
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn op_mla_three_step_matches_single_across_tiles_and_variants() {
    for sg in ["true", "false"] {
        let Some(be_single) = vulkan_with_tune(&[("mla.route", "single"), ("mla.sg_enabled", sg)])
        else {
            return;
        };
        let Some(be_three) =
            vulkan_with_tune(&[("mla.route", "three_step"), ("mla.sg_enabled", sg)])
        else {
            return;
        };

        // GLM-like shape across BM=16, BM=32, BM=64 tiles.
        for rows in [1usize, 19, 70] {
            let kv_len = 128;
            let pos = kv_len - rows;
            let (got, want) = run_mla_pair(
                &be_single,
                &be_three,
                rows,
                kv_len,
                8,
                192,
                64,
                512,
                256,
                pos,
                10_000.0,
                AttnMask::Causal,
                false,
                false,
                false,
                false,
            );
            let err = rel_l2(&got, &want);
            assert!(
                err < 3e-3,
                "GLM-like Op::Mla sg={sg} rows={rows}: rel_l2={err:e} exceeds 3e-3"
            );
        }

        // Optional feature matrix: YaRN freq_factors, key_bias, sinks, unroped, sliding window,
        // and canvas mask.
        let variants = [
            (
                "ff+bias+sinks",
                10_000.0,
                AttnMask::Causal,
                true,
                true,
                true,
            ),
            ("norope+bias", 0.0, AttnMask::Causal, false, true, false),
            (
                "sliding_window",
                10_000.0,
                AttnMask::SlidingWindow(32),
                false,
                false,
                true,
            ),
            (
                "canvas",
                10_000.0,
                AttnMask::Canvas { lo: 16 },
                false,
                false,
                false,
            ),
        ];
        for (label, theta, mask, ff, bias, sinks) in variants {
            let (got, want) = run_mla_pair(
                &be_single, &be_three, 11, 96, 4, 64, 32, 128, 128, 85, theta, mask, ff, bias,
                sinks, false,
            );
            let err = rel_l2(&got, &want);
            assert!(
                err < 3e-3,
                "variant {label} sg={sg}: rel_l2={err:e} exceeds 3e-3"
            );
        }
    }

    // Planted transposed-matrix fault on full Op::Mla must fail loudly.
    let Some(be_single) = vulkan_with_tune(&[("mla.route", "single")]) else {
        return;
    };
    let Some(be_three) = vulkan_with_tune(&[("mla.route", "three_step")]) else {
        return;
    };
    let (got_bad, want) = run_mla_pair(
        &be_single,
        &be_three,
        16,
        64,
        4,
        128,
        32,
        128,
        128,
        48,
        10_000.0,
        AttnMask::Causal,
        false,
        false,
        false,
        true,
    );
    let fault_err = rel_l2(&got_bad, &want);
    assert!(
        fault_err > 0.3,
        "planted transposed wk_b fault in Op::Mla was not caught: rel_l2={fault_err:e}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn op_mla_three_step_falls_back_cleanly_for_f32_weights() {
    let Some(be_single) = vulkan_with_tune(&[("mla.route", "single")]) else {
        return;
    };
    let Some(be_three) = vulkan_with_tune(&[("mla.route", "three_step")]) else {
        return;
    };
    let mut rng = Lcg::new(0xF320_0003);
    let (rows, kv_len, n_head, qk_nope, qk_rope, kv_lora, v_head_dim) = (8, 32, 4, 64, 32, 128, 64);
    let q_head_dim = qk_nope + qk_rope;
    let key_len = kv_lora + qk_rope;
    let out_len = rows * n_head * v_head_dim;

    let q: Vec<f32> = (0..rows * n_head * q_head_dim)
        .map(|_| rng.uniform(1.0))
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * key_len)
        .map(|_| half::f16::from_f32(rng.uniform(1.0)).to_f32())
        .collect();
    let wk: Vec<f32> = (0..n_head * kv_lora * qk_nope)
        .map(|_| rng.uniform(0.2))
        .collect();
    let wv: Vec<f32> = (0..n_head * v_head_dim * kv_lora)
        .map(|_| rng.uniform(0.2))
        .collect();

    let mut g = Graph::new();
    let qt = g.input(TensorDesc::new(vec![q.len()], DType::F32));
    let kt = g.input(TensorDesc::new(vec![k_cache.len()], DType::F16));
    let wkt = g.weight(TensorDesc::new(vec![wk.len()], DType::F32));
    let wvt = g.weight(TensorDesc::new(vec![wv.len()], DType::F32));
    let dst = g.output(TensorDesc::new(vec![out_len], DType::F32));
    g.push(Op::Mla {
        q: qt,
        k_cache: kt,
        wk_b: wkt,
        wv_b: wvt,
        dst,
        rows: rows as u32,
        kv_len: kv_len as u32,
        n_head: n_head as u32,
        q_head_dim: q_head_dim as u32,
        kv_lora_rank: kv_lora as u32,
        qk_nope_dim: qk_nope as u32,
        qk_rope_dim: qk_rope as u32,
        v_head_dim: v_head_dim as u32,
        scale: 1.0 / (q_head_dim as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: (kv_len - rows) as u32,
        theta: 10_000.0,
        freq_factors: None,
        key_bias: None,
        sinks: None,
    });
    let inputs = [
        (qt, infr_testkit::f32_bytes(&q)),
        (kt, infr_testkit::f16_bytes(&k_cache)),
        (wkt, infr_testkit::f32_bytes(&wk)),
        (wvt, infr_testkit::f32_bytes(&wv)),
    ];
    let want = infr_testkit::run_graph(&be_single, &g, &inputs, dst, out_len);
    let got = infr_testkit::run_graph(&be_three, &g, &inputs, dst, out_len);
    assert_eq!(
        got, want,
        "F32 fallback must be bitwise identical to single"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn op_mla_flash_core_matches_three_step_and_single_shallow_and_deep() {
    let Some(be_single) = vulkan_with_tune(&[("mla.route", "single")]) else {
        return;
    };
    let Some(be_three) = vulkan_with_tune(&[("mla.route", "three_step")]) else {
        return;
    };

    // 20 query heads over 1 KV head, 576/512 latent shape: shallow single-split, deep
    // multi-split (with attn_flash_combine), and non-16-multiple rows (mpad padding).
    for (splits, rows, kv_len) in [
        ("1", 16usize, 64usize),
        ("1", 19, 128),
        ("4", 16, 1024),
        ("4", 35, 2048),
    ] {
        let Some(be_flash) =
            vulkan_with_tune(&[("mla.route", "flash"), ("attn_flash.splits", splits)])
        else {
            return;
        };
        let pos = kv_len - rows;
        let (got_flash, want_single) = run_mla_pair(
            &be_single,
            &be_flash,
            rows,
            kv_len,
            20,
            192,
            64,
            512,
            256,
            pos,
            10_000.0,
            AttnMask::Causal,
            false,
            false,
            false,
            false,
        );
        let (got_three, _) = run_mla_pair(
            &be_single,
            &be_three,
            rows,
            kv_len,
            20,
            192,
            64,
            512,
            256,
            pos,
            10_000.0,
            AttnMask::Causal,
            false,
            false,
            false,
            false,
        );
        let err_vs_single = rel_l2(&got_flash, &want_single);
        let err_vs_three = rel_l2(&got_flash, &got_three);
        assert!(
            err_vs_single < 4e-3,
            "mla.route=flash splits={splits} rows={rows} kv={kv_len} vs single: rel_l2={err_vs_single:e}"
        );
        assert!(
            err_vs_three < 3e-3,
            "mla.route=flash splits={splits} rows={rows} kv={kv_len} vs three_step: rel_l2={err_vs_three:e}"
        );
    }

    // Fallback check: non-576/512 dims, SlidingWindow, Canvas, key_bias, and sinks must fall
    // back cleanly to three_step's absorbed mla.comp core (bit-identical to three_step).
    let Some(be_flash) = vulkan_with_tune(&[("mla.route", "flash")]) else {
        return;
    };
    let fallback_cases = [
        (
            "small_dims",
            16usize,
            64usize,
            64usize,
            32usize,
            128usize,
            128usize,
            AttnMask::Causal,
            false,
            false,
        ),
        (
            "sliding_window",
            16,
            128,
            192,
            64,
            512,
            256,
            AttnMask::SlidingWindow(64),
            false,
            false,
        ),
        (
            "canvas",
            16,
            128,
            192,
            64,
            512,
            256,
            AttnMask::Canvas { lo: 16 },
            false,
            false,
        ),
        (
            "key_bias",
            16,
            128,
            192,
            64,
            512,
            256,
            AttnMask::Causal,
            true,
            false,
        ),
        (
            "sinks",
            16,
            128,
            192,
            64,
            512,
            256,
            AttnMask::Causal,
            false,
            true,
        ),
        (
            "unpadded_kv",
            16,
            96,
            192,
            64,
            512,
            256,
            AttnMask::Causal,
            false,
            false,
        ),
    ];
    for (label, rows, kv_len, nope, rope, lora, vhd, mask, bias, sinks) in fallback_cases {
        let pos = kv_len - rows;
        let (got_flash, _) = run_mla_pair(
            &be_single, &be_flash, rows, kv_len, 4, nope, rope, lora, vhd, pos, 10_000.0, mask,
            false, bias, sinks, false,
        );
        let (got_three, _) = run_mla_pair(
            &be_single, &be_three, rows, kv_len, 4, nope, rope, lora, vhd, pos, 10_000.0, mask,
            false, bias, sinks, false,
        );
        assert_eq!(
            got_flash, got_three,
            "mla.route=flash fallback ({label}) must be bit-identical to three_step"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_flash_576_512_catches_planted_stride_512_v_fault() {
    let Some(be) = vulkan_with_tune(&[]) else {
        return;
    };
    let mut rng = Lcg::new(0x5765_1200);
    let (rows, kv_len, n_head, hd_k, hd_v) = (16usize, 128usize, 20usize, 576usize, 512usize);
    let pos = kv_len - rows;
    let scale = 1.0 / (hd_k as f32).sqrt();

    let q: Vec<f32> = (0..rows * n_head * hd_k)
        .map(|_| half::f16::from_f32(rng.uniform(1.5)).to_f32())
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * hd_k)
        .map(|_| half::f16::from_f32(rng.uniform(1.5)).to_f32())
        .collect();
    // Planted fault buffer: values packed at stride 512 instead of stride 576 (padded to k_cache
    // length so the buffer bounds are valid, while row indexing at stride 576 is misaligned).
    let mut v_stride_512 = vec![0.0f32; k_cache.len()];
    for j in 0..kv_len {
        v_stride_512[j * hd_v..][..hd_v].copy_from_slice(&k_cache[j * hd_k..][..hd_v]);
    }

    let q_bytes = infr_testkit::f16_bytes(&q);
    let k_bytes = infr_testkit::f16_bytes(&k_cache);
    let v_bad_bytes = infr_testkit::f16_bytes(&v_stride_512);

    let q_buf = be.alloc(q_bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(q_buf.as_ref(), &q_bytes).unwrap();
    let k_buf = be.alloc(k_bytes.len(), BufferUsage::Activations).unwrap();
    be.upload(k_buf.as_ref(), &k_bytes).unwrap();
    let v_bad_buf = be
        .alloc(v_bad_bytes.len(), BufferUsage::Activations)
        .unwrap();
    be.upload(v_bad_buf.as_ref(), &v_bad_bytes).unwrap();

    let out_len = rows * n_head * hd_v;
    let run_with = |v_buf: &dyn infr_core::backend::Buffer, n_splits: u32| -> Vec<f32> {
        let out_buf = be.alloc(out_len * 4, BufferUsage::Activations).unwrap();
        let pm_buf = be
            .alloc(
                n_splits as usize * rows * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let pl_buf = be
            .alloc(
                n_splits as usize * rows * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let po_buf = (n_splits > 1).then(|| {
            be.alloc(n_splits as usize * out_len * 4, BufferUsage::Activations)
                .unwrap()
        });
        let rec = be.recorder().unwrap();
        rec.mla_flash_576_512(
            q_buf.as_ref(),
            k_buf.as_ref(),
            v_buf,
            out_buf.as_ref(),
            po_buf.as_deref(),
            pm_buf.as_ref(),
            pl_buf.as_ref(),
            rows as u32,
            kv_len as u32,
            n_head as u32,
            pos as u32,
            scale,
            n_splits,
        );
        rec.finish().unwrap();
        let mut out = vec![0.0f32; out_len];
        be.download(out_buf.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    // Host f64 reference reading V from the first 512 columns at row stride 576.
    let mut want = vec![0.0f32; out_len];
    for r in 0..rows {
        let n_att = pos + r + 1;
        for h in 0..n_head {
            let qh = &q[(r * n_head + h) * hd_k..][..hd_k];
            let mut scores = Vec::with_capacity(n_att);
            let mut max_s = f64::NEG_INFINITY;
            for j in 0..n_att {
                let kj = &k_cache[j * hd_k..][..hd_k];
                let dot: f64 = qh
                    .iter()
                    .zip(kj)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let s = dot * f64::from(scale);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let weights: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_w: f64 = weights.iter().sum();
            let dst_off = (r * n_head + h) * hd_v;
            for d in 0..hd_v {
                let acc: f64 = (0..n_att)
                    .map(|j| weights[j] * f64::from(k_cache[j * hd_k + d]))
                    .sum();
                want[dst_off + d] = (acc / sum_w) as f32;
            }
        }
    }

    for n_splits in [1u32, 2] {
        let got_ok = run_with(k_buf.as_ref(), n_splits);
        let err_ok = rel_l2(&got_ok, &want);
        assert!(
            err_ok < 2e-3,
            "mla_flash_576_512 n_splits={n_splits} stride-576 parity failed: rel_l2={err_ok:e}"
        );
    }

    let got_bad = run_with(v_bad_buf.as_ref(), 1);
    let err_bad = rel_l2(&got_bad, &want);
    assert!(
        err_bad > 0.5,
        "planted stride-512 V fault was not caught: rel_l2={err_bad:e}"
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_flash_576_512_head_fold_matches_single_and_reference_for_decode() {
    let Some(be_single) = vulkan_with_tune(&[("mla.route", "single")]) else {
        return;
    };
    let Some(be_flash_s1) = vulkan_with_tune(&[("mla.route", "flash"), ("attn_flash.splits", "1")])
    else {
        return;
    };
    let Some(be_flash_s4) = vulkan_with_tune(&[("mla.route", "flash"), ("attn_flash.splits", "4")])
    else {
        return;
    };

    // Low-row decode (rows=1,4) with nh=20 (non-multiple of 16, exercising the head tail guard)
    // and nh=16 (exact tile), single-split and multi-split through full Op::Mla lowering.
    for (label, rows, kv_len, n_head, be_f) in [
        ("decode_nh20_s1", 1usize, 128usize, 20usize, &be_flash_s1),
        ("decode_nh20_s4", 1, 512, 20, &be_flash_s4),
        ("decode_nh16_s4", 1, 512, 16, &be_flash_s4),
        ("mtp4_nh20_s4", 4, 512, 20, &be_flash_s4),
        ("decode_nh33_s1", 1, 128, 33, &be_flash_s1),
    ] {
        let pos = kv_len - rows;
        let (got, want) = run_mla_pair(
            &be_single,
            be_f,
            rows,
            kv_len,
            n_head,
            192,
            64,
            512,
            256,
            pos,
            10_000.0,
            AttnMask::Causal,
            false,
            false,
            false,
            false,
        );
        let err = rel_l2(&got, &want);
        assert!(
            err < 2e-3,
            "mla.route=flash head-fold ({label}) disagreed with single: rel_l2={err:e}"
        );
    }

    // Direct Recorder check: mla_flash_576_512_hfold matches mla_flash_576_512 at rows=1, nh=20.
    let mut rng = Lcg::new(0xDECA_F576);
    let (rows, kv_len, n_head, hd_k, hd_v) = (1usize, 256usize, 20usize, 576usize, 512usize);
    let pos = kv_len - rows;
    let scale = 1.0 / (hd_k as f32).sqrt();
    let mpad = 16usize;
    let mut q_pad = vec![0.0f32; mpad * n_head * hd_k];
    for x in &mut q_pad[..rows * n_head * hd_k] {
        *x = half::f16::from_f32(rng.uniform(1.5)).to_f32();
    }
    let k_cache: Vec<f32> = (0..kv_len * hd_k)
        .map(|_| half::f16::from_f32(rng.uniform(1.5)).to_f32())
        .collect();
    let q_bytes = infr_testkit::f16_bytes(&q_pad);
    let k_bytes = infr_testkit::f16_bytes(&k_cache);
    let q_buf = be_flash_s4
        .alloc(q_bytes.len(), BufferUsage::Activations)
        .unwrap();
    be_flash_s4.upload(q_buf.as_ref(), &q_bytes).unwrap();
    let k_buf = be_flash_s4
        .alloc(k_bytes.len(), BufferUsage::Activations)
        .unwrap();
    be_flash_s4.upload(k_buf.as_ref(), &k_bytes).unwrap();

    for n_splits in [1u32, 4] {
        let out_row = be_flash_s4
            .alloc(mpad * n_head * hd_v * 4, BufferUsage::Activations)
            .unwrap();
        let pm_row = be_flash_s4
            .alloc(
                n_splits as usize * mpad * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let pl_row = be_flash_s4
            .alloc(
                n_splits as usize * mpad * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let po_row = (n_splits > 1).then(|| {
            be_flash_s4
                .alloc(
                    n_splits as usize * mpad * n_head * hd_v * 4,
                    BufferUsage::Activations,
                )
                .unwrap()
        });
        let rec = be_flash_s4.recorder().unwrap();
        rec.mla_flash_576_512(
            q_buf.as_ref(),
            k_buf.as_ref(),
            k_buf.as_ref(),
            out_row.as_ref(),
            po_row.as_deref(),
            pm_row.as_ref(),
            pl_row.as_ref(),
            rows as u32,
            kv_len as u32,
            n_head as u32,
            pos as u32,
            scale,
            n_splits,
        );
        rec.finish().unwrap();
        let mut want = vec![0.0f32; rows * n_head * hd_v];
        be_flash_s4
            .download(out_row.as_ref(), bytemuck::cast_slice_mut(&mut want))
            .unwrap();

        let out_hf = be_flash_s4
            .alloc(rows * n_head * hd_v * 4, BufferUsage::Activations)
            .unwrap();
        let pm_hf = be_flash_s4
            .alloc(
                n_splits as usize * rows * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let pl_hf = be_flash_s4
            .alloc(
                n_splits as usize * rows * n_head * 4,
                BufferUsage::Activations,
            )
            .unwrap();
        let po_hf = (n_splits > 1).then(|| {
            be_flash_s4
                .alloc(
                    n_splits as usize * rows * n_head * hd_v * 4,
                    BufferUsage::Activations,
                )
                .unwrap()
        });
        let rec = be_flash_s4.recorder().unwrap();
        rec.mla_flash_576_512_hfold(
            q_buf.as_ref(),
            k_buf.as_ref(),
            k_buf.as_ref(),
            out_hf.as_ref(),
            po_hf.as_deref(),
            pm_hf.as_ref(),
            pl_hf.as_ref(),
            rows as u32,
            kv_len as u32,
            n_head as u32,
            pos as u32,
            scale,
            n_splits,
        );
        rec.finish().unwrap();
        let mut got = vec![0.0f32; rows * n_head * hd_v];
        be_flash_s4
            .download(out_hf.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();

        let err = rel_l2(&got, &want);
        assert!(
            err < 1e-5,
            "mla_flash_576_512_hfold n_splits={n_splits} disagreed with row-tiled flash: rel_l2={err:e}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mla_non_coopmat_fma_gemm_and_nc_fa_576_512_match_reference() {
    // Runs on any Vulkan GPU (including coopmat GPUs) by invoking the non-coopmat FMA GEMM and
    // attn_nc_fa_hd576_512* kernels directly across GQA=1/2/4, sinks, and SlidingWindow.
    let mut cfg = Config::default();
    let Some(be) = infr_testkit::gpu_or_skip(VulkanBackend::new_with(Arc::new(cfg.clone()))) else {
        return;
    };

    // 1. Batched multi-head Q8_0 FMA GEMM parity across m=1, 19, 65 and strided layouts.
    let mut rng = Lcg::new(0xFA11_BAC4);
    for (m, n_head, n, k, a_extra, c_extra) in [
        (1usize, 20usize, 512usize, 192usize, 64usize, 64usize),
        (19, 20, 256, 512, 0, 0),
        (65, 8, 192, 64, 32, 16),
    ] {
        let a_hs = k + a_extra;
        let a_rs = n_head * a_hs;
        let c_hs = n + c_extra;
        let c_rs = n_head * c_hs;
        let a: Vec<f32> = (0..m * a_rs).map(|_| rng.uniform(1.0)).collect();
        let w_f32: Vec<f32> = (0..n_head * n * k).map(|_| rng.uniform(0.5)).collect();
        let w_q8 = quantize_q8_0(&w_f32);

        // Dequantize Q8_0 on host for exact f64 reference.
        let mut w_deq = vec![0.0f32; n_head * n * k];
        for (bi, blk) in w_q8.as_chunks::<34>().0.iter().enumerate() {
            let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            for j in 0..32 {
                w_deq[bi * 32 + j] = d * f32::from(blk[2 + j] as i8);
            }
        }
        let mut want = vec![0.0f32; m * c_rs];
        for r in 0..m {
            for h in 0..n_head {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += f64::from(a[r * a_rs + h * a_hs + kk])
                            * f64::from(w_deq[(h * n + col) * k + kk]);
                    }
                    want[r * c_rs + h * c_hs + col] = acc as f32;
                }
            }
        }

        let a_buf = be.alloc(a.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(a_buf.as_ref(), bytemuck::cast_slice(&a)).unwrap();
        let w_buf = be.alloc(w_q8.len(), BufferUsage::Weights).unwrap();
        be.upload(w_buf.as_ref(), &w_q8).unwrap();
        let c_buf = be.alloc(want.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(
            c_buf.as_ref(),
            bytemuck::cast_slice(&vec![0.0f32; want.len()]),
        )
        .unwrap();

        let rec = be.recorder().unwrap();
        rec.matmul_native_q8_batched_heads_fma(
            a_buf.as_ref(),
            w_buf.as_ref(),
            c_buf.as_ref(),
            m as u32,
            n_head as u32,
            n as u32,
            k as u32,
            a_rs as u32,
            a_hs as u32,
            c_rs as u32,
            c_hs as u32,
        );
        rec.finish().unwrap();
        let mut got = vec![0.0f32; want.len()];
        be.download(c_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let err = rel_l2(&got, &want);
        assert!(
            err < 1e-5,
            "matmul_native_q8_batched_heads_fma (m={m}, nh={n_head}, n={n}, k={k}) failed: rel_l2={err:e}"
        );
    }

    // 2. Non-coopmat 576/512 flash core (attn_nc_fa_hd576_512*) across GQA=1/2/4, sinks,
    //    SlidingWindow, and unpadded rows/kv_len.
    let (rows, kv_len, n_head, hd_k, hd_v) = (19usize, 100usize, 20usize, 576usize, 512usize);
    let pos = kv_len - rows;
    let scale = 1.0 / (hd_k as f32).sqrt();
    let q: Vec<f32> = (0..rows * n_head * hd_k)
        .map(|_| half::f16::from_f32(rng.uniform(1.5)).to_f32())
        .collect();
    let k_cache: Vec<f32> = (0..kv_len * hd_k)
        .map(|_| half::f16::from_f32(rng.uniform(1.5)).to_f32())
        .collect();
    let sinks_vals: Vec<f32> = (0..n_head).map(|_| rng.uniform(2.0)).collect();
    let q_bytes = infr_testkit::f16_bytes(&q);
    let k_bytes = infr_testkit::f16_bytes(&k_cache);

    let host_ref = |window: usize, sinks: Option<&[f32]>| -> Vec<f32> {
        let mut want = vec![0.0f32; rows * n_head * hd_v];
        for r in 0..rows {
            let qp = pos + r;
            let lo = if window > 0 {
                (qp + 1).saturating_sub(window)
            } else {
                0
            };
            let hi = (qp + 1).min(kv_len);
            for h in 0..n_head {
                let qh = &q[(r * n_head + h) * hd_k..][..hd_k];
                let mut scores = Vec::with_capacity(hi - lo);
                let mut max_s = sinks.map_or(f64::NEG_INFINITY, |s| f64::from(s[h]));
                for j in lo..hi {
                    let kj = &k_cache[j * hd_k..][..hd_k];
                    let dot: f64 = qh
                        .iter()
                        .zip(kj)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let s = dot * f64::from(scale);
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let weights: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                let mut sum_w: f64 = weights.iter().sum();
                if let Some(s) = sinks {
                    sum_w += (f64::from(s[h]) - max_s).exp();
                }
                let dst_off = (r * n_head + h) * hd_v;
                for d in 0..hd_v {
                    let acc: f64 = (lo..hi)
                        .enumerate()
                        .map(|(idx, j)| weights[idx] * f64::from(k_cache[j * hd_k + d]))
                        .sum();
                    want[dst_off + d] = (acc / sum_w) as f32;
                }
            }
        }
        want
    };

    for (gqa_str, window, use_sinks) in [
        ("1", 0usize, false),
        ("2", 0, false),
        ("4", 0, false),
        ("4", 48, false),
        ("1", 0, true),
    ] {
        cfg = Config::default();
        cfg.kernels.vulkan.tune.pin("attn_nc_fa.gqa_heads", gqa_str);
        let be_g = VulkanBackend::new_with(Arc::new(cfg.clone())).unwrap();
        let q_buf = be_g.alloc(q_bytes.len(), BufferUsage::Activations).unwrap();
        be_g.upload(q_buf.as_ref(), &q_bytes).unwrap();
        let k_buf = be_g.alloc(k_bytes.len(), BufferUsage::Activations).unwrap();
        be_g.upload(k_buf.as_ref(), &k_bytes).unwrap();
        let out_buf = be_g
            .alloc(rows * n_head * hd_v * 4, BufferUsage::Activations)
            .unwrap();
        let sk_buf = use_sinks.then(|| {
            let b = be_g.alloc(n_head * 4, BufferUsage::Weights).unwrap();
            be_g.upload(b.as_ref(), bytemuck::cast_slice(&sinks_vals))
                .unwrap();
            b
        });
        let rec = be_g.recorder().unwrap();
        rec.mla_nc_fa_576_512(
            q_buf.as_ref(),
            k_buf.as_ref(),
            k_buf.as_ref(),
            out_buf.as_ref(),
            rows as u32,
            kv_len as u32,
            n_head as u32,
            pos as u32,
            window as u32,
            scale,
            kv_len as u32,
            sk_buf.as_deref(),
        );
        rec.finish().unwrap();
        let mut got = vec![0.0f32; rows * n_head * hd_v];
        be_g.download(out_buf.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let want = host_ref(window, use_sinks.then_some(sinks_vals.as_slice()));
        let err = rel_l2(&got, &want);
        assert!(
            err < 1e-4,
            "mla_nc_fa_576_512 (gqa={gqa_str}, window={window}, sinks={use_sinks}) failed: rel_l2={err:e}"
        );
    }
}
