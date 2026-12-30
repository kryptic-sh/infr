//! Linear projections: grouped output, K-quant int8 bounds and the activation memo.

use super::*;

// ── The grouped low-rank output projection (deepseek4's wo_a/wo_b) ───────────────────────────
//
// NO new op: `deepseek4.cpp` reshapes the (de-roped) attention output to `[o_group_dim, n_groups,
// nt]`, permutes, and runs ONE batched `ggml_mul_mat` against `wo_a` reshaped to `[o_group_dim,
// o_lora_rank, n_groups]`. Because that batch axis is the OUTERMOST axis of both operands, group
// `g` is exactly `Op::Linear` over rows `[g*o_lora_rank, (g+1)*o_lora_rank)` of `wo_a` — which is
// what `Op::Linear::w_off` already selects (`w_off = g*o_lora_rank*o_group_dim`, row-aligned) —
// applied to columns `[g*o_group_dim, (g+1)*o_group_dim)` of the output row, which is what
// `Op::CopyStrided` already slices. So the composition below IS the batched matmul, built out of
// two ops the seam already emits for exactly this shape of job (qwen35 splits its interleaved q|k|v
// rows the same way). A batched-GEMM op would have one caller and one shape.

/// Hand-written reference for the grouped projection, in f64, from `deepseek4.cpp`'s
/// `attn_wo_a` block: for each token row and each group `g`,
/// `oa[r, g*o_lora_rank + i] = Σ_d out[r, g*o_group_dim + d] * wo_a[g][i, d]`, then the plain
/// `wo_b` Linear over the concatenated `[nt, o_lora_rank*n_groups]`.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn grouped_out_proj_ref(
    out: &[f32],
    wo_a: &[f32],
    wo_b: &[f32],
    m: usize,
    n_groups: usize,
    o_group_dim: usize,
    o_lora_rank: usize,
    n_embd: usize,
    // Force every group to read group 0's weights AND group 0's input slice — the mistake a
    // hard-coded offset makes.
    pin_group0: bool,
) -> Vec<f32> {
    let oa_w = o_lora_rank * n_groups;
    let mut oa = vec![0f64; m * oa_w];
    for r in 0..m {
        for g in 0..n_groups {
            let sg = if pin_group0 { 0 } else { g };
            for i in 0..o_lora_rank {
                let wrow = (sg * o_lora_rank + i) * o_group_dim;
                let xoff = r * (n_groups * o_group_dim) + sg * o_group_dim;
                oa[r * oa_w + g * o_lora_rank + i] = (0..o_group_dim)
                    .map(|d| out[xoff + d] as f64 * wo_a[wrow + d] as f64)
                    .sum();
            }
        }
    }
    let mut dst = vec![0f32; m * n_embd];
    for r in 0..m {
        for o in 0..n_embd {
            dst[r * n_embd + o] = (0..oa_w)
                .map(|i| oa[r * oa_w + i] * wo_b[o * oa_w + i] as f64)
                .sum::<f64>() as f32;
        }
    }
    dst
}

/// V4's grouped low-rank output projection composes out of ops that already exist:
/// `CopyStrided` (slice group `g`'s columns) → `Linear { w_off }` (group `g`'s `wo_a` rows) →
/// `CopyStrided` (place into the concatenated `oa`) per group, then one `Linear` for `wo_b`.
///
/// The groups genuinely differ — group `g`'s weights are scaled by `(g+1)` — so a version that
/// reused group 0's weights (or group 0's input slice) for every group produces a different answer.
/// That variant is not merely described: the test BUILDS it (`pin_group0`, both offsets forced to
/// 0) and asserts the real graph does not match it, so the offsets are proven load-bearing.
///
/// `wo_a` is **bf16**, not f32, and that is load-bearing rather than incidental: Vulkan's
/// `Op::Linear` accepts `w_off` only on the offset-capable NATIVE-block kernels
/// (`NATIVE_DENSE_DTYPES` — every quant format plus bf16), and refuses it outright on the f32/f16
/// fallbacks ("Linear w_off on a non-native weight"). A real V4 GGUF's `wo_a` is quantized, so the
/// composition holds in production; an f32 `wo_a` would need a per-group pack copy instead. The
/// reference rounds `wo_a` through bf16 first, so the comparison stays a test of the grouping and
/// not of the weight's precision.
#[test]
fn grouped_output_projection_composes_from_linear_and_copystrided() {
    let cpu = infr_cpu::CpuBackend::new();
    // `o_group_dim` (the per-group `in_f`) and `oa_w` are multiples of 32: the native-block GEMV /
    // GEMM kernels `w_off` rides on quantize the activation in 32-wide blocks, and an `in_f` below
    // that granularity yields all-zero output rather than an error. V4's real `o_group_dim` is
    // `n_head*head_dim/o_groups`, comfortably above it.
    let (m, nh, hd, n_groups, o_lora_rank, n_embd) =
        (3usize, 4usize, 32usize, 4usize, 8usize, 32usize);
    let o_group_dim = nh * hd / n_groups;
    let oa_w = o_lora_rank * n_groups;

    // Group g's weights scaled by (g+1): the groups are unmistakably different. Rounded through
    // bf16, which is the dtype actually uploaded (see this test's doc on `w_off`).
    let wo_a: Vec<f32> = synth(n_groups * o_lora_rank * o_group_dim, 21)
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            half::bf16::from_f32(v * ((i / (o_lora_rank * o_group_dim)) + 1) as f32).to_f32()
        })
        .collect();
    let wo_a_bytes: Vec<u8> = wo_a
        .iter()
        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
        .collect();
    let wo_b = synth(n_embd * oa_w, 23);
    let outi = synth(m * nh * hd, 25);

    let build = |pin_group0: bool| {
        let mut g = Graph::new();
        let out = g.input(f32d(m * nh * hd));
        let wa = g.weight(TensorDesc::new(
            vec![n_groups * o_lora_rank * o_group_dim],
            DType::Bf16,
        ));
        let wb = g.weight(f32d(n_embd * oa_w));
        let oa = g.internal(f32d(m * oa_w));
        let dst = g.output(f32d(m * n_embd));
        for gi in 0..n_groups {
            let src_g = if pin_group0 { 0 } else { gi };
            let packed = g.internal(f32d(m * o_group_dim));
            let proj = g.internal(f32d(m * o_lora_rank));
            g.push(Op::CopyStrided {
                src: out,
                src_off: (src_g * o_group_dim) as u32,
                src_stride: (nh * hd) as u32,
                dst: packed,
                dst_off: 0,
                dst_stride: o_group_dim as u32,
                rows: m as u32,
                n: o_group_dim as u32,
            });
            g.push(Op::Linear {
                x: packed,
                weight: wa,
                dst: proj,
                m: m as u32,
                in_f: o_group_dim as u32,
                out_f: o_lora_rank as u32,
                w_off: (src_g * o_lora_rank * o_group_dim) as u32,
            });
            g.push(Op::CopyStrided {
                src: proj,
                src_off: 0,
                src_stride: o_lora_rank as u32,
                dst: oa,
                dst_off: (gi * o_lora_rank) as u32,
                dst_stride: oa_w as u32,
                rows: m as u32,
                n: o_lora_rank as u32,
            });
        }
        g.push(Op::Linear {
            x: oa,
            weight: wb,
            dst,
            m: m as u32,
            in_f: oa_w as u32,
            out_f: n_embd as u32,
            w_off: 0,
        });
        (g, out, wa, wb, dst)
    };

    let want = grouped_out_proj_ref(
        &outi,
        &wo_a,
        &wo_b,
        m,
        n_groups,
        o_group_dim,
        o_lora_rank,
        n_embd,
        false,
    );
    let pinned = grouped_out_proj_ref(
        &outi,
        &wo_a,
        &wo_b,
        m,
        n_groups,
        o_group_dim,
        o_lora_rank,
        n_embd,
        true,
    );
    let gap = maxerr(&want, &pinned);
    println!("GroupedOutProj grouped-vs-pinned reference gap={gap:e}");
    assert!(
        gap > 0.1,
        "input not well posed: pinning every group to group 0 would pass (gap={gap:e})"
    );

    // Bespoke runner: `wa` is bf16 BYTES, which `run` (f32 slices) cannot upload.
    let go = |be: &dyn Backend, pin_group0: bool| -> Vec<f32> {
        let (g, out, wa, wb, dst) = build(pin_group0);
        let plan = be.compile(&g).expect("compile");
        let up = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).expect("alloc");
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = up(bytemuck::cast_slice(&outi), BufferUsage::Activations);
        let ab = up(&wo_a_bytes, BufferUsage::Weights);
        let bb = up(bytemuck::cast_slice(&wo_b), BufferUsage::Weights);
        let ob = be.alloc(m * n_embd * 4, BufferUsage::Readback).unwrap();
        let mut b = Bindings::new();
        b.bind(out, xb.as_ref());
        b.bind(wa, ab.as_ref());
        b.bind(wb, bb.as_ref());
        b.bind(dst, ob.as_ref());
        be.execute(plan.as_ref(), &b).expect("execute");
        let mut o = vec![0f32; m * n_embd];
        be.download(ob.as_ref(), bytemuck::cast_slice_mut(&mut o))
            .unwrap();
        o
    };

    let check = |be: &dyn Backend, name: &str| {
        let got = go(be, false);
        let e = maxerr(&got, &want);
        println!("GroupedOutProj({name}) vs ref max_err={e:e}");
        assert!(e < 1e-4, "{name}: grouped projection wrong: max_err={e:e}");

        // The RED case, executed: same graph with both offsets pinned to group 0.
        let got_p = go(be, true);
        let e = maxerr(&got_p, &pinned);
        println!("GroupedOutProj({name}) pinned vs pinned-ref max_err={e:e}");
        assert!(
            e < 1e-4,
            "{name}: the pinned variant does not even match its own reference ({e:e}) — the test \
             is not measuring what it claims"
        );
        assert!(
            maxerr(&got, &got_p) > 0.1,
            "{name}: pinning every group to group 0 changed nothing — w_off/src_off are not \
             reaching the kernels"
        );
    };
    check(&cpu, "cpu");
    if let Some(vk) = gpu() {
        check(&vk, "vulkan");
    }
}

// ---- K-quant prefill `Op::Linear`: what int8 activations may cost.
//
// The Vulkan prefill GEMMs for Q4_K/Q5_K/Q6_K quantize the activations to int8 per 32-element
// block (`quant_q8`: d = amax/127 in f32, codes q = round(x/d), d stored as f16 and Σq as an
// int16) before an integer dot — the int8 cooperative-matrix GEMM on devices that run it, the dp4a
// mmq GEMM on devices without f16 coopmat. Against the exact product of the f32 activations and
// the dequantized weight, with each block's weight written w = s_w·q + min (min = 0 for Q6_K), the
// error per 32-block is at most
//   Σ|s_w·q|·e + |min|·(16·d·(1+2⁻²⁰) + |Σq|·max(d·2⁻¹¹, 2⁻²⁵))
//   e = ½·d·(1+2⁻²⁰) + 127·max(d·2⁻¹¹, 2⁻²⁵)
//   |Σq| ≤ ⌊|Σx|/d + 16·(1+2⁻²⁰)⌋, and no more than 32·127; 0 where d = 0
// The scaled part: half a code step (the 2⁻²⁰ covers the f32 rounding of x/d), plus the f16
// rounding of d — relative 2⁻¹¹ while d is a normal f16, half the subnormal spacing (2⁻²⁵)
// below that — over at most 127 codes. The min part: the reader takes dA·Σq, with dA the stored
// scale, for Σx. d·Σq is within the 32 codes' half steps (16·d) of Σx, and dA's rounding of d
// counts |Σq| times; the product of an f16 and that integer is exact in f32. The inputs below hit
// both edges: blocks whose sum is near zero and blocks whose scale is an f16 subnormal (amax under
// 127·2⁻¹⁴ ≈ 0.0078).
//
// This is a worst-case bound, and loose: the codes' errors add with random signs, and the
// measured worst sits near a tenth of it. It is the contract the activation quantization is held
// to, not the test with teeth for a decode slip — that is `infr-vulkan`'s
// `i8cm_kq_matches_its_decomposition`, which holds the kernel to its own decomposition within
// 1e-5 of the term sum.

/// A valid K-quant bank of `n_elems` weights: random quant and scale bits, small super-scales.
#[cfg(not(target_os = "macos"))]
fn kq_bank(dt: DType, n_elems: usize, seed: u64) -> Vec<u8> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let mut rng = rngr::Lcg64::new(seed);
    let mut byte = || (rng.next_u64() >> 33) as u8;
    let mut out = Vec::with_capacity(n_elems / epb * bpb);
    for _ in 0..n_elems / epb {
        let mut b: Vec<u8> = (0..bpb).map(|_| byte()).collect();
        let d = half::f16::from_f32(0.004 + byte() as f32 * 1e-5).to_le_bytes();
        let dmin = half::f16::from_f32(0.01 + byte() as f32 * 1e-5).to_le_bytes();
        match dt {
            DType::Q4K | DType::Q5K => {
                b[0..2].copy_from_slice(&d);
                b[2..4].copy_from_slice(&dmin);
            }
            DType::Q6K => b[208..210].copy_from_slice(&d),
            other => panic!("no synth for {other:?}"),
        }
        out.extend_from_slice(&b);
    }
    out
}

/// Each 32-block's `min` (`−dmin·mn`; 0 for Q6_K): the dequant of the bank with its quant bits
/// cleared.
#[cfg(not(target_os = "macos"))]
fn kq_block_mins(dt: DType, bank: &[u8]) -> Vec<f32> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let quant_bytes = match dt {
        DType::Q4K => 16..144,
        DType::Q5K => 16..176,
        DType::Q6K => return vec![0.0; bank.len() / bpb * epb / 32],
        other => panic!("no mins for {other:?}"),
    };
    let mut zeroed = bank.to_vec();
    for block in zeroed.chunks_mut(bpb) {
        block[quant_bytes.clone()].fill(0);
    }
    let w = infr_gguf::dequant::dequant_block(dt, &zeroed).unwrap();
    w.chunks(32).map(|c| c[0]).collect()
}

/// Upload `inputs` (f32) and `weights` (raw bytes), execute `g` on `be`, and download `outs`.
#[cfg(not(target_os = "macos"))]
fn run_bytes(
    be: &dyn Backend,
    g: &Graph,
    inputs: &[(TensorId, &[f32])],
    weights: &[(TensorId, &[u8])],
    outs: &[(TensorId, usize)],
) -> Vec<Vec<f32>> {
    let plan = be.compile(g).expect("compile");
    let mut keep = Vec::new();
    for (id, data) in inputs {
        let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
        keep.push((*id, b));
    }
    for (id, bytes) in weights {
        let b = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        keep.push((*id, b));
    }
    for (id, n) in outs {
        keep.push((*id, be.alloc(n * 4, BufferUsage::Readback).unwrap()));
    }
    let mut b = Bindings::new();
    for (id, buf) in &keep {
        b.bind(*id, buf.as_ref());
    }
    be.execute(plan.as_ref(), &b).expect("execute");
    outs.iter()
        .map(|(id, n)| {
            let (_, buf) = keep.iter().find(|(k, _)| k == id).unwrap();
            let mut o = vec![0f32; *n];
            be.download(buf.as_ref(), bytemuck::cast_slice_mut(&mut o))
                .unwrap();
            o
        })
        .collect()
}

/// A one-Linear graph: `[m, in_f]` input through `out_f` rows of `bank` from element `w_off`.
#[cfg(not(target_os = "macos"))]
fn kq_linear_run(
    be: &dyn Backend,
    dt: DType,
    bank: &[u8],
    x: &[f32],
    (m, in_f, out_f, w_off): (usize, usize, usize, usize),
) -> Vec<f32> {
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let mut g = Graph::new();
    let xi = g.input(f32d(m * in_f));
    let w = g.weight(TensorDesc::new(vec![bank.len() / bpb * epb], dt));
    let dst = g.output(f32d(m * out_f));
    g.push(Op::Linear {
        x: xi,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: w_off as u32,
    });
    run_bytes(be, &g, &[(xi, x)], &[(w, bank)], &[(dst, m * out_f)]).remove(0)
}

/// Which int8 coopmat tile a Linear should take through the adapter, when the device runs it.
#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum KqTile {
    Large,
    Medium,
}

/// Activations whose blocks cycle through four kinds: two with a mean of either sign (a block
/// summing to zero would hide the min term), one near zero mean, one whose amax puts its scale in
/// the f16 subnormal range.
#[cfg(not(target_os = "macos"))]
fn kq_activations(m: usize, in_f: usize) -> Vec<f32> {
    (0..m * in_f)
        .map(|i| {
            let b = i / 32;
            let wave = (i as f32 * 0.37).sin();
            match b % 4 {
                0 | 1 => (wave + ((b % 7) as f32 - 3.0) * 0.2) * (0.5 + (b % 13) as f32 * 0.25),
                2 => wave * (0.5 + (b % 13) as f32 * 0.25),
                _ => wave * 0.003,
            }
        })
        .collect()
}

/// One prefill-shaped K-quant Linear on Vulkan, held to the int8-activation bound above. On a
/// device that runs the int8 coopmat GEMM the Linear must have taken it, at `tile`; elsewhere the
/// bound is checked on the device's own GEMM and the test says so.
#[cfg(not(target_os = "macos"))]
fn kquant_linear_within_int8_bound(
    dt: DType,
    (m, in_f, out_f, w_off): (usize, usize, usize, usize),
    tile: KqTile,
) {
    let Some(vk) = gpu() else {
        infr_testkit::note_skip(&format_args!("kquant_linear_{dt:?}: no Vulkan device"));
        return;
    };
    let bank = kq_bank(dt, w_off + out_f * in_f, 0x5eed ^ dt as u64);
    let w = infr_gguf::dequant::dequant_block(dt, &bank).unwrap();
    let mins = kq_block_mins(dt, &bank);
    let x = kq_activations(m, in_f);
    let before = vk.i8cm_kq_counts();
    let got = kq_linear_run(&vk, dt, &bank, &x, (m, in_f, out_f, w_off));
    let after = vk.i8cm_kq_counts();
    if vk.int8_coopmat_prefill() {
        let ran = (
            after.large_tile - before.large_tile,
            after.medium_tile - before.medium_tile,
        );
        let want = match tile {
            KqTile::Large => (1, 0),
            KqTile::Medium => (0, 1),
        };
        assert_eq!(
            ran, want,
            "{dt:?}: the Linear did not take the int8 coopmat GEMM at the {tile:?} tile"
        );
    } else {
        eprintln!(
            "kquant_linear_{dt:?}: no int8 coopmat GEMM on this device — bound checked on its own \
             prefill GEMM"
        );
    }

    let nblk = in_f / 32;
    let p11 = 2f64.powi(-11);
    let sub = 2f64.powi(-25);
    let slop = 1.0 + 2f64.powi(-20);
    // Per activation block: its scale d and Σx.
    let act: Vec<(f64, f64)> = x
        .chunks(32)
        .map(|xs| {
            let d = xs.iter().fold(0f32, |a, v| a.max(v.abs())) as f64 / 127.0;
            (d, xs.iter().map(|v| *v as f64).sum())
        })
        .collect();
    // Per weight block: Σ|w − min| and min.
    let wts: Vec<(f64, f64)> = (0..out_f * nblk)
        .map(|ob| {
            let min = mins[w_off / 32 + ob] as f64;
            let ws = &w[w_off + ob * 32..][..32];
            (ws.iter().map(|v| (*v as f64 - min).abs()).sum(), min)
        })
        .collect();
    use rayon::prelude::*;
    let rows: Vec<(f64, f64)> = (0..m)
        .into_par_iter()
        .map(|r| {
            let xr = &x[r * in_f..][..in_f];
            let (mut worst_bound, mut worst_rel) = (0f64, 0f64);
            for o in 0..out_f {
                let wr = &w[w_off + o * in_f..][..in_f];
                let (mut exact, mut abs) = (0f64, 0f64);
                for (xv, wv) in xr.iter().zip(wr) {
                    let t = *xv as f64 * *wv as f64;
                    exact += t;
                    abs += t.abs();
                }
                let mut bound = 0f64;
                for b in 0..nblk {
                    let (d, sx) = act[r * nblk + b];
                    let (scaled, min) = wts[o * nblk + b];
                    let e = 0.5 * d * slop + 127.0 * (d * p11).max(sub);
                    // An all-zero block stores d = 0 and codes of 0.
                    let sum_q = if d == 0.0 {
                        0.0
                    } else {
                        (sx.abs() / d + 16.0 * slop).floor().min(32.0 * 127.0)
                    };
                    let s_err = 16.0 * d * slop + sum_q * (d * p11).max(sub);
                    bound += scaled * e + min.abs() * s_err;
                }
                // f32 accumulation over the row, on whichever side: far below the terms above.
                let noise = 1e-5 * abs;
                let g = got[r * out_f + o] as f64;
                let err = (g - exact).abs();
                assert!(
                    err <= bound + noise,
                    "{dt:?}: row {r} col {o}: got {g} want {exact}, error {err:e} over the int8 \
                     bound {bound:e}"
                );
                worst_bound = worst_bound.max(err / (bound + noise));
                worst_rel = worst_rel.max(err / abs);
            }
            (worst_bound, worst_rel)
        })
        .collect();
    let worst_bound = rows.iter().fold(0f64, |a, r| a.max(r.0));
    let worst_rel = rows.iter().fold(0f64, |a, r| a.max(r.1));
    println!(
        "K-quant Linear {dt:?} m={m} {in_f}x{out_f} on vulkan: worst error / bound = \
         {worst_bound:.3}, worst error / Σ|x·w| = {worst_rel:e}"
    );
}

/// The medium tile: a token count off every tile, a weight 64 rows into its tensor, a grid well
/// under twice any GPU's compute units.
#[cfg(not(target_os = "macos"))]
const KQ_MEDIUM: (usize, usize, usize, usize) = (200, 1024, 512, 64 * 1024);
/// The large tile: a grid of 384 large tiles, past twice the compute units of any GPU up to 192.
#[cfg(not(target_os = "macos"))]
const KQ_LARGE: (usize, usize, usize, usize) = (512, 512, 12288, 0);

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q4k_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q4K, KQ_MEDIUM, KqTile::Medium);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q4k_large_tile_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q4K, KQ_LARGE, KqTile::Large);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q5k_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q5K, KQ_MEDIUM, KqTile::Medium);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q5k_large_tile_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q5K, KQ_LARGE, KqTile::Large);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q6k_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q6K, KQ_MEDIUM, KqTile::Medium);
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_linear_q6k_large_tile_within_int8_bound() {
    kquant_linear_within_int8_bound(DType::Q6K, KQ_LARGE, KqTile::Large);
}

// ---- The quantized-activation memo (`lower_op`'s `mmv_memo`).
//
// Consecutive Linears reading the same activations reuse one `quant_q8` of them. Each case runs a
// graph whose Linears could reuse a stale copy if the memo were wrong, and compares every output
// bitwise with the same Linear run alone in its own graph (which quantizes for itself).

/// `src` copied into the internal `dst` (`rows` x `n`), the way a layer's norm fills the scratch
/// the next projections read.
#[cfg(not(target_os = "macos"))]
fn kq_copy(g: &mut Graph, src: TensorId, dst: TensorId, rows: usize, n: usize) {
    g.push(Op::CopyStrided {
        src,
        src_off: 0,
        src_stride: n as u32,
        dst,
        dst_off: 0,
        dst_stride: n as u32,
        rows: rows as u32,
        n: n as u32,
    });
}

#[cfg(not(target_os = "macos"))]
fn kq_lin(
    g: &mut Graph,
    x: TensorId,
    w: TensorId,
    dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
) {
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
}

/// Three Linears on one input quantize it once and match three Linears that each quantize; a
/// Linear after the input was rewritten quantizes again; a Linear after a multi-row GEMV on the
/// same input (whose memo names the GEMV's own scratch) does not trust it.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn kquant_quant_memo_matches_per_projection_quantization() {
    let Some(vk) = gpu() else {
        infr_testkit::note_skip(&"kquant_quant_memo: no Vulkan device");
        return;
    };
    if !vk.int8_coopmat_prefill() {
        infr_testkit::note_skip(&"kquant_quant_memo: no int8 coopmat GEMM on this device");
        return;
    }
    let dt = DType::Q4K;
    let (epb, bpb) = infr_gguf::block_layout(dt);
    let wdesc = |n: usize| TensorDesc::new(vec![n / bpb * epb], dt);
    let alone = |bank: &[u8], x: &[f32], m: usize, in_f: usize, out_f: usize| {
        kq_linear_run(&vk, dt, bank, x, (m, in_f, out_f, 0))
    };
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits());

    // Shared input: q, k and v from one copy.
    let (m, in_f) = (200usize, 1024usize);
    let outs = [1024usize, 256, 256];
    let banks: Vec<Vec<u8>> = outs
        .iter()
        .enumerate()
        .map(|(i, o)| kq_bank(dt, o * in_f, 0x7a11 + i as u64))
        .collect();
    let x0 = kq_activations(m, in_f);
    let x1: Vec<f32> = x0.iter().map(|v| -0.5 * v + 0.1).collect();
    {
        let mut g = Graph::new();
        let src = g.input(f32d(m * in_f));
        let x = g.internal(f32d(m * in_f));
        kq_copy(&mut g, src, x, m, in_f);
        let ws: Vec<TensorId> = banks.iter().map(|b| g.weight(wdesc(b.len()))).collect();
        let ds: Vec<TensorId> = outs.iter().map(|o| g.output(f32d(m * o))).collect();
        for i in 0..3 {
            kq_lin(&mut g, x, ws[i], ds[i], m, in_f, outs[i]);
        }
        let before = vk.i8cm_kq_counts();
        let got = run_bytes(
            &vk,
            &g,
            &[(src, &x0)],
            &ws.iter()
                .zip(&banks)
                .map(|(w, b)| (*w, b.as_slice()))
                .collect::<Vec<_>>(),
            &ds.iter()
                .zip(&outs)
                .map(|(d, o)| (*d, m * o))
                .collect::<Vec<_>>(),
        );
        let quants = vk.i8cm_kq_counts().quant_passes - before.quant_passes;
        assert_eq!(quants, 1, "q, k and v on one input should quantize it once");
        for i in 0..3 {
            assert!(
                same(&got[i], &alone(&banks[i], &x0, m, in_f, outs[i])),
                "projection {i} on the shared quantization differs from quantizing alone"
            );
        }
    }

    // The input rewritten between two Linears: the second must quantize the new contents.
    {
        let mut g = Graph::new();
        let s0 = g.input(f32d(m * in_f));
        let s1 = g.input(f32d(m * in_f));
        let x = g.internal(f32d(m * in_f));
        let wq = g.weight(wdesc(banks[0].len()));
        let wk = g.weight(wdesc(banks[1].len()));
        let dq = g.output(f32d(m * outs[0]));
        let dk = g.output(f32d(m * outs[1]));
        kq_copy(&mut g, s0, x, m, in_f);
        kq_lin(&mut g, x, wq, dq, m, in_f, outs[0]);
        kq_copy(&mut g, s1, x, m, in_f);
        kq_lin(&mut g, x, wk, dk, m, in_f, outs[1]);
        let got = run_bytes(
            &vk,
            &g,
            &[(s0, &x0), (s1, &x1)],
            &[(wq, &banks[0]), (wk, &banks[1])],
            &[(dq, m * outs[0]), (dk, m * outs[1])],
        );
        assert!(
            same(&got[1], &alone(&banks[1], &x1, m, in_f, outs[1])),
            "a Linear after its input was rewritten reused the stale quantization"
        );
    }

    // A multi-row GEMV (8 rows, an 8M-element weight) and then a GEMM (a width past the GEMV
    // band) on the same input: the GEMV's memo names its own scratch, which the GEMM must not
    // read as its own.
    {
        let (m, in_f, o_a, o_b) = (8usize, 4096usize, 2048usize, 12288usize);
        let ba = kq_bank(dt, o_a * in_f, 0xa1);
        let bb = kq_bank(dt, o_b * in_f, 0xb2);
        let xs = kq_activations(m, in_f);
        let mut g = Graph::new();
        let src = g.input(f32d(m * in_f));
        let x = g.internal(f32d(m * in_f));
        let wa = g.weight(wdesc(ba.len()));
        let wb = g.weight(wdesc(bb.len()));
        let da = g.output(f32d(m * o_a));
        let db = g.output(f32d(m * o_b));
        kq_copy(&mut g, src, x, m, in_f);
        kq_lin(&mut g, x, wa, da, m, in_f, o_a);
        kq_lin(&mut g, x, wb, db, m, in_f, o_b);
        let before = vk.i8cm_kq_counts();
        let got = run_bytes(
            &vk,
            &g,
            &[(src, &xs)],
            &[(wa, &ba), (wb, &bb)],
            &[(da, m * o_a), (db, m * o_b)],
        );
        let after = vk.i8cm_kq_counts();
        assert_eq!(
            after.medium_tile + after.large_tile - before.medium_tile - before.large_tile,
            1,
            "only the wide Linear should take the int8 coopmat GEMM"
        );
        assert!(
            same(&got[1], &alone(&bb, &xs, m, in_f, o_b)),
            "the GEMM read the multi-row GEMV's quantization as its own"
        );
    }
}

/// Float prefill routing and math parity against `CpuBackend` across the F32 (`m = 4..=65`,
/// plain and fused `Linear+Add`) and F16 (`m = 8..=65`, crossing `m = 16 -> 17` and `64 -> 65`)
/// bands, under both `gemm.fma_wide_min_m = 65` (`NcGemm::Fma`) and `gemm.fma_wide_min_m = 9`
/// (`NcGemm::FmaWide`) with `gemm.float_coopmat = false`.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore]
fn float_prefill_f32_and_f16_crossover_parity() {
    let make_vk = |fma_wide_min_m: usize| -> Option<infr_vulkan::VulkanBackend> {
        let mut cfg = infr_testkit::env_config();
        cfg.kernels.vulkan.tune.pin("gemm.float_coopmat", "false");
        cfg.kernels
            .vulkan
            .tune
            .pin("gemm.fma_wide_min_m", &fma_wide_min_m.to_string());
        infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new_with(std::sync::Arc::new(
            cfg,
        )))
    };
    let Some(vk_fma) = make_vk(65) else {
        return;
    };
    let Some(vk_wide) = make_vk(9) else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (in_f, out_f) = (256usize, 128usize);

    // F32 weights: small-m GEMV (4, 8), Fma/FmaWide crossover (9, 16, 17, 32, 64, 65), plain and
    // fused Linear+Add.
    let w_f32 = synth(out_f * in_f, 41);
    let w_f32_bytes: Vec<u8> = bytemuck::cast_slice(&w_f32).to_vec();
    for &m in &[4usize, 8, 9, 16, 17, 32, 64, 65] {
        let x = synth(m * in_f, 53 + m);
        let r = synth(m * out_f, 71 + m);
        for fused in [false, true] {
            let mut g = Graph::new();
            let xi = g.input(f32d(m * in_f));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
            let ri = fused.then(|| g.input(f32d(m * out_f)));
            let lin_dst = if fused {
                g.internal(f32d(m * out_f))
            } else {
                g.output(f32d(m * out_f))
            };
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: lin_dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let out_id = if let Some(ri) = ri {
                let d = g.output(f32d(m * out_f));
                g.push(Op::Add {
                    a: lin_dst,
                    b: ri,
                    dst: d,
                    n: (m * out_f) as u32,
                });
                d
            } else {
                lin_dst
            };
            let mut ins: Vec<(TensorId, &[f32])> = vec![(xi, &x)];
            if let Some(ri) = ri {
                ins.push((ri, &r));
            }
            let want = run_bytes(
                &cpu,
                &g,
                &ins,
                &[(wi, &w_f32_bytes)],
                &[(out_id, m * out_f)],
            )
            .pop()
            .unwrap();
            for (label, vk) in [("fma(65)", &vk_fma), ("wide(9)", &vk_wide)] {
                let got = run_bytes(vk, &g, &ins, &[(wi, &w_f32_bytes)], &[(out_id, m * out_f)])
                    .pop()
                    .unwrap();
                let err = maxerr(&got, &want);
                assert!(
                    err < 1e-3,
                    "F32 {label} m={m} fused={fused}: maxerr {err} >= 1e-3"
                );
            }
        }
    }

    // F16 weights: native_mrow_f16* (8, 16) and m > 16 crossover (17, 24, 32, 64, 65), plain and
    // fused Linear+Add.
    let w_f16_bytes: Vec<u8> = synth(out_f * in_f, 89)
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    for &m in &[8usize, 16, 17, 24, 32, 64, 65] {
        let x = synth(m * in_f, 101 + m);
        let r = synth(m * out_f, 113 + m);
        for fused in [false, true] {
            let mut g = Graph::new();
            let xi = g.input(f32d(m * in_f));
            let wi = g.weight(TensorDesc::new(vec![out_f, in_f], DType::F16));
            let ri = fused.then(|| g.input(f32d(m * out_f)));
            let lin_dst = if fused {
                g.internal(f32d(m * out_f))
            } else {
                g.output(f32d(m * out_f))
            };
            g.push(Op::Linear {
                x: xi,
                weight: wi,
                dst: lin_dst,
                m: m as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
                w_off: 0,
            });
            let out_id = if let Some(ri) = ri {
                let d = g.output(f32d(m * out_f));
                g.push(Op::Add {
                    a: lin_dst,
                    b: ri,
                    dst: d,
                    n: (m * out_f) as u32,
                });
                d
            } else {
                lin_dst
            };
            let mut ins: Vec<(TensorId, &[f32])> = vec![(xi, &x)];
            if let Some(ri) = ri {
                ins.push((ri, &r));
            }
            let want = run_bytes(
                &cpu,
                &g,
                &ins,
                &[(wi, &w_f16_bytes)],
                &[(out_id, m * out_f)],
            )
            .pop()
            .unwrap();
            for (label, vk) in [("fma(65)", &vk_fma), ("wide(9)", &vk_wide)] {
                let got = run_bytes(vk, &g, &ins, &[(wi, &w_f16_bytes)], &[(out_id, m * out_f)])
                    .pop()
                    .unwrap();
                let err = maxerr(&got, &want);
                assert!(
                    err < 1e-3,
                    "F16 {label} m={m} fused={fused}: maxerr {err} >= 1e-3"
                );
            }
        }
    }
}
