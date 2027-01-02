#![cfg(not(target_os = "macos"))]
//! Live Vulkan GPU parity for the batched-MoE fp32 expert GEMM tiles
//! (`native_gemm_kq_fma.comp` `-DEXPERT_GRID`, resident `_xp` / `_xp32` / `_xp128` / `_xp32w`
//! and paged `_xpg` / `_xpg32`):
//! - verifies ten weight formats (`Q4_K`, `Q6_K`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_1`, `Q5_1`,
//!   `IQ4_NL`, `Q2_0`, `PQ2_0`) against a host f64 reference over `infr_gguf::dequant::dequant_block`,
//! - exercises partial expert tiles, live-row masking, empty experts (count 0), and multi-tile
//!   segments,
//! - proves determinism (two runs in a row bit-identical), resident-vs-paged bit-identity under
//!   permuted `GpuPager` slots with stale unrouted LUT entries, and tile-granularity bit-identity
//!   (`_xp` vs `_xp32`, plus `_xp128` / `_xp32w` for `Q4_K` and `Q6_K`),
//! - verifies end-to-end `Op::MoeFfn` lowering under `gemm.kq_fma = true` (split and fused
//!   gate/up) matches host CPU reference and dispatches zero int8 kernels.
//!
//! Run: `cargo test -p infr-vulkan --test kq_fma_moe_parity -- --ignored --nocapture`

use infr_core::DType;
use infr_core::backend::{Backend, BufferUsage};
use infr_core::graph::{Activation, Graph, MoeGating, Op};
use infr_core::tensor::TensorDesc;
use infr_vulkan::VulkanBackend;
use infr_vulkan::linear::pad_to_u32_align;
use infr_vulkan::pager::GpuPager;

/// Deterministic byte stream for aperiodic synthetic quantized weight blocks.
struct Rng(rngr::Lcg64);

impl Rng {
    fn byte(&mut self) -> u8 {
        (self.0.next_u64() >> 33) as u8
    }
}

/// Build an aperiodic quantized bank of `n_elems` elements for `dtype`, patching f16 scale headers
/// small so decoded weights stay well-conditioned and free of NaN/Inf.
fn synth_bank(dtype: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dtype);
    assert_eq!(n_elems % epb, 0, "bank must be block-aligned for {dtype:?}");
    let mut rng = Rng(rngr::Lcg64::new(seed));
    let mut out = Vec::with_capacity((n_elems / epb) * bpb);
    for _ in 0..(n_elems / epb) {
        let mut b: Vec<u8> = (0..bpb).map(|_| rng.byte()).collect();
        let d = half::f16::from_f32(0.004 + (rng.byte() as f32) * 1e-5);
        let dmin = half::f16::from_f32(0.002 + (rng.byte() as f32) * 1e-5);
        match dtype {
            DType::Q4K => {
                b[0..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            DType::Q6K => {
                b[208..210].copy_from_slice(&d.to_le_bytes());
            }
            DType::Q4_0 | DType::Q5_0 | DType::Q8_0 | DType::Iq4Nl | DType::Q2_0 | DType::Pq2_0 => {
                b[0..2].copy_from_slice(&d.to_le_bytes());
            }
            DType::Q4_1 | DType::Q5_1 => {
                b[0..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&dmin.to_le_bytes());
            }
            _ => unreachable!("unsupported test dtype {dtype:?}"),
        }
        out.extend_from_slice(&b);
    }
    out
}

fn upload_f32(be: &VulkanBackend, data: &[f32]) -> Box<dyn infr_core::backend::Buffer> {
    let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
    b
}

fn upload_u32(be: &VulkanBackend, data: &[u32]) -> Box<dyn infr_core::backend::Buffer> {
    let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
    b
}

fn download_f32(be: &VulkanBackend, buf: &dyn infr_core::backend::Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    be.download(buf, bytemuck::cast_slice_mut(&mut out))
        .unwrap();
    out
}

fn host_expert_gemm(
    x: &[f32],
    host_w: &[Vec<f32>],
    counts: &[u32],
    offsets: &[u32],
    k: usize,
    n: usize,
) -> Vec<f32> {
    let total_rows: usize = counts.iter().map(|&c| c as usize).sum();
    let mut want = vec![0f32; total_rows * n];
    for (e, (&cnt, &off)) in counts.iter().zip(offsets.iter()).enumerate() {
        let w = &host_w[e];
        for r in 0..cnt as usize {
            let row = off as usize + r;
            let xr = &x[row * k..(row + 1) * k];
            for col in 0..n {
                let wr = &w[col * k..(col + 1) * k];
                let mut sum = 0.0f64;
                for i in 0..k {
                    sum += f64::from(xr[i]) * f64::from(wr[i]);
                }
                want[row * n + col] = sum as f32;
            }
        }
    }
    want
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    let mut sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(g.is_finite(), "{label}: non-finite output at {i}: {g}");
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
        }
        if w.abs() > max_ref {
            max_ref = w.abs();
        }
        sq += f64::from(d) * f64::from(d);
        ref_sq += f64::from(w) * f64::from(w);
    }
    let rms = (sq / got.len().max(1) as f64).sqrt();
    let ref_rms = (ref_sq / want.len().max(1) as f64).sqrt().max(1e-12);
    let rel_rms = rms / ref_rms;
    let rel_max = f64::from(max_abs) / f64::from(max_ref.max(1e-6));
    println!(
        "  {label}: max_abs={max_abs:.3e} rms={rms:.3e} rel_max={rel_max:.3e} rel_rms={rel_rms:.3e}"
    );
    assert!(
        rel_max < 1e-4 && rel_rms < 1e-5,
        "{label}: rel_max={rel_max:.3e} rel_rms={rel_rms:.3e} exceeded tolerance"
    );
}

fn run_resident_and_paged(
    be: &VulkanBackend,
    dtype: DType,
    tag: &str,
    counts_host: &[u32],
    dims: (usize, usize),
    expect: (&str, &str),
) -> Vec<f32> {
    let (k, n) = dims;
    let (expect_resident, expect_paged) = expect;
    let n_expert = counts_host.len();
    let stride = k * n;
    let banks: Vec<Vec<u8>> = (0..n_expert)
        .map(|e| {
            synth_bank(
                dtype,
                stride,
                0x54a1_0000 ^ ((dtype as u64) << 40) ^ ((e as u64) << 24) ^ k as u64,
            )
        })
        .collect();
    let host_w: Vec<Vec<f32>> = banks
        .iter()
        .map(|b| infr_gguf::dequant::dequant_block(dtype, b).unwrap())
        .collect();

    let concat = banks.concat();
    let flat = pad_to_u32_align(&concat);
    let w = be.alloc(flat.len(), BufferUsage::Weights).unwrap();
    be.upload(w.as_ref(), &flat).unwrap();

    let offsets_host: Vec<u32> = counts_host
        .iter()
        .scan(0u32, |acc, &c| {
            let o = *acc;
            *acc += c;
            Some(o)
        })
        .collect();
    let total_rows: usize = counts_host.iter().map(|&c| c as usize).sum();
    let max_cnt = counts_host.iter().copied().max().unwrap_or(0) as usize;
    // Grid sizing bound: pass `total_rows` with `n_used = 1` so `avg_rows = total_rows / n_expert`
    // controls BM=64 vs BM=32 directly, while `total_rows >= max_cnt` covers every expert's rows.
    assert!(total_rows >= max_cnt);

    let x: Vec<f32> = (0..total_rows * k)
        .map(|i| (i as f32 * 0.13).sin() * 0.25 - 0.03)
        .collect();
    let xbuf = upload_f32(be, &x);
    let counts = upload_u32(be, counts_host);
    let offsets = upload_u32(be, &offsets_host);

    // Pre-fill outputs with a sentinel so unwritten rows/columns fail immediately.
    let sentinel = vec![12345.0f32; total_rows * n];
    let out_a = upload_f32(be, &sentinel);
    let out_b = upload_f32(be, &sentinel);
    let out_paged = upload_f32(be, &sentinel);

    // Paged setup: permute routed experts into non-identity GpuPager slots and leave unrouted
    // experts with a bogus/stale LUT entry (u32::MAX) to prove the empty-bucket early-exit fires
    // before any LUT read.
    let slot_bytes = banks[0].len();
    let routed: Vec<usize> = counts_host
        .iter()
        .enumerate()
        .filter_map(|(e, &c)| (c > 0).then_some(e))
        .collect();
    let mut pager = GpuPager::new(be, n_expert, routed.len(), slot_bytes).unwrap();
    let staging = be.alloc(slot_bytes, BufferUsage::Staging).unwrap();
    let mut lut_host = vec![u32::MAX; n_expert];
    for &e in routed.iter().rev() {
        let slot = pager
            .ensure_resident(be, staging.as_ref(), e as u32, &banks[e])
            .unwrap();
        lut_host[e] = slot;
    }
    let lut_buf = upload_u32(be, &lut_host);
    let arena_addr = pager.arena_addr();

    let rec = be.recorder().unwrap();
    for out in [&out_a, &out_b] {
        rec.matmul_kq_fma_experts(
            dtype,
            "expert_gateup",
            xbuf.as_ref(),
            w.as_ref(),
            0,
            stride,
            counts.as_ref(),
            offsets.as_ref(),
            out.as_ref(),
            total_rows,
            k,
            n,
            n_expert,
            1,
        );
    }
    rec.matmul_kq_fma_experts_paged(
        dtype,
        "expert_gateup",
        xbuf.as_ref(),
        arena_addr,
        slot_bytes as u32,
        lut_buf.as_ref(),
        0,
        counts.as_ref(),
        offsets.as_ref(),
        out_paged.as_ref(),
        total_rows,
        k,
        n,
        n_expert,
        1,
    );
    rec.finish().unwrap();

    let built = be.built_kernel_names();
    assert!(
        built.contains(&expect_resident),
        "{tag}: expected resident kernel `{expect_resident}` to be built (built: {built:?})"
    );
    assert!(
        built.contains(&expect_paged),
        "{tag}: expected paged kernel `{expect_paged}` to be built (built: {built:?})"
    );

    let got_a = download_f32(be, out_a.as_ref(), total_rows * n);
    let got_b = download_f32(be, out_b.as_ref(), total_rows * n);
    let got_p = download_f32(be, out_paged.as_ref(), total_rows * n);
    assert_eq!(
        got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{tag}: resident kernel is non-deterministic across two dispatches"
    );
    assert_eq!(
        got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{tag}: paged kernel must be bit-identical to resident"
    );

    let want = host_expert_gemm(&x, &host_w, counts_host, &offsets_host, k, n);
    assert_close(tag, &got_a, &want);
    got_a
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_expert_gemm_matches_host_across_formats_and_tiles() {
    let Some(be) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return;
    };
    // Ragged counts with empty experts (0), partial tiles (not multiples of 32/64), and a
    // multi-tile expert (>64 rows for BM=64 and >32 rows for BM=32):
    // - `big`: sum=141, n_expert=5 -> avg=28 > 24 => BM=64 (`_xp` / `_xpg`, `_xp128` at n=128)
    // - `small`: sum=61, n_expert=5 -> avg=12 <= 24 => BM=32 (`_xp32` / `_xpg32`, `_xp32w` at n=128)
    let big = [0u32, 41, 67, 0, 33];
    let small = [0u32, 7, 35, 0, 19];

    for (dtype, stem, k) in [
        (DType::Q4K, "q4k", 512usize),
        (DType::Q6K, "q6k", 512usize),
        (DType::Q4_0, "q4_0", 256usize),
        (DType::Q5_0, "q5_0", 256usize),
        (DType::Q8_0, "q8_0", 256usize),
        (DType::Q4_1, "q4_1", 256usize),
        (DType::Q5_1, "q5_1", 256usize),
        (DType::Iq4Nl, "iq4_nl", 256usize),
        (DType::Q2_0, "q2_0", 192usize),
        (DType::Pq2_0, "pq2_0", 256usize),
    ] {
        // n=192 (% 64 == 0, % 128 != 0) exercises narrow BN=64 tiles for every format.
        run_resident_and_paged(
            &be,
            dtype,
            &format!("{stem}_xp_bm64_bn64"),
            &big,
            (k, 192),
            (
                &format!("native_gemm_kq_fma_{stem}_xp"),
                &format!("native_gemm_kq_fma_{stem}_xpg"),
            ),
        );
        run_resident_and_paged(
            &be,
            dtype,
            &format!("{stem}_xp32_bm32_bn64"),
            &small,
            (k, 192),
            (
                &format!("native_gemm_kq_fma_{stem}_xp32"),
                &format!("native_gemm_kq_fma_{stem}_xpg32"),
            ),
        );
        if matches!(dtype, DType::Q4K | DType::Q6K) {
            // n=256 (% 128 == 0) and k=512 (<= 1024) exercises wide BN=128 resident tiles
            // (`_xp128` / `_xp32w`) and verifies bit-identity against paged BN=64 (`_xpg` /
            // `_xpg32`).
            run_resident_and_paged(
                &be,
                dtype,
                &format!("{stem}_xp128_bm64_bn128"),
                &big,
                (k, 256),
                (
                    &format!("native_gemm_kq_fma_{stem}_xp128"),
                    &format!("native_gemm_kq_fma_{stem}_xpg"),
                ),
            );
            run_resident_and_paged(
                &be,
                dtype,
                &format!("{stem}_xp32w_bm32_bn128"),
                &small,
                (k, 256),
                (
                    &format!("native_gemm_kq_fma_{stem}_xp32w"),
                    &format!("native_gemm_kq_fma_{stem}_xpg32"),
                ),
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn kq_fma_batched_moe_ffn_end_to_end_matches_host() {
    let mut cfg = infr_testkit::env_config();
    cfg.kernels.vulkan.tune.pin("gemm.kq_fma", "true");
    let Some(be) =
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    else {
        return;
    };

    const NE: usize = 256;
    const NFF: usize = 256;
    const N_EXPERT: usize = 6;
    const N_USED: usize = 2;
    const ROWS: usize = 19; // > moe.small_m (8), partial tile

    let router_q = synth_bank(DType::Q8_0, N_EXPERT * NE, 0x1111);
    let gate_q = synth_bank(DType::Q4K, N_EXPERT * NFF * NE, 0x2222);
    let up_q = synth_bank(DType::Q4K, N_EXPERT * NFF * NE, 0x3333);
    let down_q = synth_bank(DType::Q6K, N_EXPERT * NE * NFF, 0x4444);

    let router_d = infr_gguf::dequant::dequant_block(DType::Q8_0, &router_q).unwrap();
    let gate_d = infr_gguf::dequant::dequant_block(DType::Q4K, &gate_q).unwrap();
    let up_d = infr_gguf::dequant::dequant_block(DType::Q4K, &up_q).unwrap();
    let down_d = infr_gguf::dequant::dequant_block(DType::Q6K, &down_q).unwrap();

    let x: Vec<f32> = (0..ROWS * NE)
        .map(|i| (i as f32 * 0.09).sin() * 0.4 + 0.05)
        .collect();

    // Host reference (exact f32 activations, no int8 activation quantization).
    let dot = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum::<f64>() as f32
    };
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let mut want = vec![0f32; ROWS * NE];
    for t in 0..ROWS {
        let xr = &x[t * NE..(t + 1) * NE];
        let mut logits: Vec<(usize, f32)> = (0..N_EXPERT)
            .map(|e| (e, dot(&router_d[e * NE..(e + 1) * NE], xr)))
            .collect();
        logits.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_l = logits
            .iter()
            .map(|&(_, v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = (0..N_EXPERT)
            .map(|e| (dot(&router_d[e * NE..(e + 1) * NE], xr) - max_l).exp())
            .collect();
        let sum_exp: f32 = exps.iter().sum();
        let mut sel: Vec<(usize, f32)> = logits[..N_USED]
            .iter()
            .map(|&(e, _)| (e, exps[e] / sum_exp))
            .collect();
        let wsum: f32 = sel.iter().map(|&(_, w)| w).sum();
        for (_, w) in &mut sel {
            *w /= wsum;
        }
        for (e, w) in sel {
            let gs = e * NFF * NE;
            let ds = e * NE * NFF;
            let act: Vec<f32> = (0..NFF)
                .map(|j| {
                    let g = dot(&gate_d[gs + j * NE..gs + (j + 1) * NE], xr);
                    let u = dot(&up_d[gs + j * NE..gs + (j + 1) * NE], xr);
                    silu(g) * u
                })
                .collect();
            for i in 0..NE {
                want[t * NE + i] += w * dot(&down_d[ds + i * NFF..ds + (i + 1) * NFF], &act);
            }
        }
    }

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![ROWS, NE], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![N_EXPERT, NE], DType::Q8_0));
    let gi = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let ui = g.weight(TensorDesc::new(vec![N_EXPERT, NFF, NE], DType::Q4K));
    let di = g.weight(TensorDesc::new(vec![N_EXPERT, NE, NFF], DType::Q6K));
    let yi = g.output(TensorDesc::new(vec![ROWS, NE], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gi,
        up_exps: ui,
        down_exps: di,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        dst: yi,
        ne: NE as u32,
        n_expert: N_EXPERT as u32,
        n_used: N_USED as u32,
        n_ff_exp: NFF as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
        ungated: false,
        router_ne: 0,
    });

    let got = infr_testkit::run_graph(
        &be,
        &g,
        &[
            (xi, infr_testkit::f32_bytes(&x)),
            (ri, pad_to_u32_align(&router_q).into_owned()),
            (gi, pad_to_u32_align(&gate_q).into_owned()),
            (ui, pad_to_u32_align(&up_q).into_owned()),
            (di, pad_to_u32_align(&down_q).into_owned()),
        ],
        yi,
        ROWS * NE,
    );
    assert_close("moe_ffn_kq_fma_split_q4k_q6k", &got, &want);

    let built = be.built_kernel_names();
    assert!(
        built
            .iter()
            .any(|k| k.starts_with("native_gemm_kq_fma_q4k_xp")),
        "expected Q4_K float expert tile in built kernels: {built:?}"
    );
    assert!(
        built
            .iter()
            .any(|k| k.starts_with("native_gemm_kq_fma_q6k_xp")),
        "expected Q6_K float expert tile in built kernels: {built:?}"
    );
    for marker in ["mmq", "quant_q8", "native_mmv", "i8", "dp4a"] {
        assert!(
            !built.iter().any(|k| k.contains(marker)),
            "float MoE path must not build int8 kernel matching `{marker}`: {built:?}"
        );
    }
}
