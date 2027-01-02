//! Batched expert FFN parity with the host.

use super::quant_blocks::{
    deq_iq4_nl, deq_iq4_xs, deq_q2_k, deq_q3_k, deq_q4_0, deq_q4_1, deq_q4k, deq_q5_1, deq_q5k,
    deq_q8, iq4_nl, iq4_xs, q2_k, q3_k, q4_0, q4_1, q4k, q5_1, q5k, q8_0,
};
use super::*;

/// llama4's exact routing shape on the BATCHED path (large `rows`, id-native mmq experts):
/// sigmoid gating, no renorm, top-1, weight-before-FFN. Twin of
/// `moe_ffn_llama4_small_m_matches_host` — same math, but exercises the packed
/// bucket-scatter → `silu_mul*_weight_before` (post-GEMM, pre-activation, folded into the
/// activation with no separate `moe_weight_scale` dispatch) →
/// `moe_scatter_reduce(prescaled)` sequence the batched path uses instead of the small-m
/// path's per-slot GEMV + `moe_accumulate(prescaled)`. No shipped llama4 GGUF reaches this
/// path today (Scout's Q2_K expert banks have no dp4a-mmq kernel — see the `llama4` arch
/// note), but a future non-codebook-quant llama4 checkpoint would.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_batched_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 1usize, 256usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — see `moe_ffn_batched_split_q5k_down_matches_host`'s rationale (256-term
    // dots need damping to stay in the int8-activation-quant's well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q8(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale;
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            // The batched path reads int8-quantized activations (quant_q8 + gather_rows for
            // gate/up, quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                    silu(w * g) * (w * u)
                })
                .collect();
            let actvq = deq_q8(&q8_0(&actv));
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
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
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Sigmoid,
            norm_w: false,
            weight_before: true,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let built = be_.built_kernel_names();
        assert!(
            !built.contains(&"moe_weight_scale"),
            "llama4 batched MoE still dispatched moe_weight_scale: {built:?}"
        );
        assert!(
            built
                .iter()
                .any(|k| k.starts_with("silu_mul") && k.ends_with("_weight_before")),
            "llama4 batched MoE did not fold weight_before into a silu_mul*_weight_before build: \
             {built:?}"
        );
        assert!(
            !built.iter().any(|k| matches!(
                *k,
                "silu_mul" | "silu_mul_q8" | "silu_mul_fused" | "silu_mul_fused_q8"
            )),
            "llama4 batched MoE still built an unweighted SiLU activation: {built:?}"
        );
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "llama4 batched moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// The `rows>moe_small_m_threshold()` (batched, GPU-resident routing) twin of
/// `moe_ffn_fused_scaled_matches_host`: diffusion-gemma's ACTUAL production dtypes (fused Q4_K
/// gate_up, not Q8_0 — exercises `matmul_mmq_experts`'s Q4_K path with `gu_width = 2*nff`) +
/// Q8_0 down (exercises the new `native_gemm_mmq_q8_0_xp` kernel) + per-expert `down_scale`
/// (exercises the `moe_bucket_scatter_scaled` dscale-into-bucket_wts path) + a separate
/// `router_x` (exercises the batched routing prologue reading `router_x`, not `x`) + GELU
/// (gemma's activation, not qwen3moe's SiLU). `ne=256` is the minimum Q4_K superblock width
/// (256-element blocks); the real model's ne=2816=11×256. Runs rows=5 (below the small-m
/// threshold — exercises the id-indexed GEMV fast path's multi-row widening, `Op::MoeFfn`'s
/// OTHER new-code branch introduced alongside it), rows=9 (above threshold, a ragged non-
/// 64-aligned row count — exercises the batched GEMM's row-tile overread/clip path, the
/// scenario rows=5 used to cover before the small-m threshold existed), and rows=256
/// (diffusion-gemma's canvas width). The host reference's int8-activation rounding models the
/// BATCHED path's `quant_q8`/`gather_rows` step exactly (rows=9, rows=256); for rows=5 the
/// small-m path skips that quantization (reads `x`/`actv` at full f32 precision via
/// `linear_native_id_multi`), so the reference only bounds the small-m result from above (its
/// error is quantization noise being ADDED to the reference, not present in `got`) — still
/// covered by the shared tolerance below, which was sized for the two-quantization-layer case.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q8(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[5usize, 9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
        // (and hence the whole output) would diverge from this host reference.
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path's expert GEMMs read int8-quantized activations (`quant_q8` +
            // `gather_rows`, symmetric per-32-block — SAME scheme as the `q8_0` weight
            // helper above), NOT full-precision `x` — unlike the per-token path's
            // `linear_native_id_multi` GEMV, which dequants weights against f32 x directly.
            // Round-trip `xr` (gate/up input) and `actv` (down input) through it so the host
            // reference matches what the GPU shader actually reads.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            in_scale: None,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Tolerance is looser than the single-quantization-layer precedent tests' 3e-3: this
        // path stacks TWO lossy layers the per-token tests never exercise — Q4_K (4-bit, ~10x
        // coarser than Q8_0) gate/up weights AND int8-quantized activations (`quant_q8`/
        // `gather_rows`) on ne=256 (8x the precedent tests' ne=32) — verified in isolation
        // (`matmul_mmq_experts` alone, skewed non-64-aligned expert counts) at ~0.008 max
        // absolute error on comparable data; this loop's ~0.01-0.02 (measured empirically)
        // compounds that through GELU + a second (down) quantization. 2e-2 stays two orders of
        // magnitude below a wrong-dtype/stride/scale/routing bug (which corrupts a whole
        // expert's O(1) contribution, not a couple percent of it).
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused-scaled moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched `MoeFfn` with BOTH per-expert `in_scale` and `down_scale` (exercises
/// `moe_bucket_scatter_scaled_ids` + `moe_id_scale` on packed rows) matches host reference.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_in_scale_and_down_scale_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let in_scale: Vec<f32> = (0..n_expert).map(|e| 1.4 - 0.2 * e as f32).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.15 * e as f32).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let mut want = vec![0f32; rows * ne];
    for t in 0..rows {
        let xt = deq_q8(&q8_0(&x[t * ne..(t + 1) * ne]));
        let logits: Vec<f32> = (0..n_expert)
            .map(|e| dot(&rd[e * ne..(e + 1) * ne], &x[t * ne..(t + 1) * ne]))
            .collect();
        let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let psum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= psum);
        let mut idx: Vec<usize> = (0..n_expert).collect();
        idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        idx.truncate(n_used);
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
        for &e in &idx {
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = in_scale[e] * dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xt);
                    let u = in_scale[e] * dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xt);
                    silu(g) * u
                })
                .collect();
            let actvq = deq_q8(&q8_0(&actv));
            let w_e = probs[e] / wsum * down_scale[e];
            for i in 0..ne {
                want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
            }
        }
    }

    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let isi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
    g.push(Op::MoeFfn {
        x: xi,
        router_x: xi,
        router: ri,
        gate_exps: gi,
        up_exps: ui,
        down_exps: di,
        in_scale: Some(isi),
        down_scale: Some(dsi),
        fused_gate_up: false,
        dst: yi,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: nff as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: infr_core::graph::MoeGating::Softmax,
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
    let mk = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let gb = mk(&gq, BufferUsage::Weights);
    let ub = mk(&uq, BufferUsage::Weights);
    let db = mk(&dq, BufferUsage::Weights);
    let isb = mk(bytemuck::cast_slice(&in_scale), BufferUsage::Weights);
    let dsb = mk(bytemuck::cast_slice(&down_scale), BufferUsage::Weights);
    let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let plan = be_.compile(&g).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    bind.bind(gi, gb.as_ref());
    bind.bind(ui, ub.as_ref());
    bind.bind(di, db.as_ref());
    bind.bind(isi, isb.as_ref());
    bind.bind(dsi, dsb.as_ref());
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..rows * ne {
        assert!(
            (got[i] - want[i]).abs() < 2e-2,
            "batched in_scale+down_scale mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// Batched split-gate MoeFfn with a Q5_K down bank — qwen35moe's unsloth-dynamic (UD) quant
/// shape (Q4_K gate/up + Q5_K down on most layers, SiLU, router_x == x, no down_scale).
/// Exercises the `native_gemm_mmq_q5k_xp` kernel (min-carrying like Q4_K → binds `sact`)
/// through the full GPU-resident routing pipeline at rows=9 (ragged, non-64-aligned row
/// tiles) and rows=256. Host reference structure and int8-activation rounding follow
/// `moe_ffn_batched_fused_scaled_matches_host` (see its tolerance rationale).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x weight amplitude vs the precedent tests: this shape's dots run over 256 terms at
    // BOTH stages (Q5_K's 256-element superblock forces nff=256, vs the fused test's nff=32),
    // and full-amplitude weights push SwiGLU activations into a dynamic range where the
    // per-32-block int8 activation quant (codes on f16-rounded scales, not modeled by the host
    // reference) costs more; damped, both stages stay well-conditioned and the shared 2e-2
    // tolerance holds with margin.
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q5k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q5k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            // The batched path reads int8-quantized activations (quant_q8 + gather_rows for
            // gate/up, quant_q8 for the down input) — round-trip both so the reference matches.
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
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
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched split-gate MoeFfn with NON-Q4_K gate/up — the shape this test targets is exactly
/// what the batched path rejected before the `matmul_mmq_experts` dtype widening (`mmq_ok` in
/// `batched_ffn`): gate=Q5_K (min-carrying → binds `sact`, same kernel family as Q4_K),
/// up=Q8_0 (symmetric → NO `sact`), down=Q4_K. Deliberately gives gate and up DIFFERENT
/// dtypes with DIFFERENT `sact` requirements (unlike `moe_ffn_batched_split_q5k_down_matches_host`,
/// where gate/up share one dtype) — this is the case that would silently corrupt output (or
/// hit a binding-count mismatch) if `gate_needs_sact`/`up_needs_sact` weren't threaded
/// per-role and independently from `down_needs_sact`. Host reference structure and
/// int8-activation rounding follow `moe_ffn_batched_fused_scaled_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q5k_gate_up_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // 0.3x amplitude — same rationale as `moe_ffn_batched_split_q5k_down_matches_host`
    // (256-term dots at both stages need damping to stay in the int8-activation-quant's
    // well-conditioned range).
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q5k(&gate), q8_0(&up), q4k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q5k(&gq), deq_q8(&uq), deq_q4k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q5K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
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
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q5k/q8_0 gate-up moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Batched fused-gate_up MoeFfn with a Q5_1 down bank — gemma-4-26B-A4B-it-GGUF's shipped
/// shape (Q4_K fused gate_up + Q5_1 down on 29/30 layers, GELU, per-expert `down_scale`,
/// separate `router_x`). Same structure as `moe_ffn_batched_fused_scaled_matches_host` (which
/// covers this exact shape with a Q8_0 down bank) with the down dtype swapped to Q5_1 —
/// exercises the new `native_gemm_mmq_q5_1_xp` kernel's min-term (`w = d*q + m`, PLUS
/// convention, no superblock) through the full GPU-resident batched routing pipeline at
/// rows=9 (ragged, non-64-aligned row tiles) and rows=256.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q5_1_down_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), q5_1(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), deq_q5_1(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5_1));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            in_scale: None,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        // Same tolerance rationale as `moe_ffn_batched_fused_scaled_matches_host`: two lossy
        // layers (Q4_K gate/up + int8-quantized activations) stacked through GELU + a second
        // (Q5_1) down quantization.
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused q5_1-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Shared body for the new-format batched-fused-down parity tests below: same shape as
/// `moe_ffn_batched_fused_q5_1_down_matches_host` (Q4_K fused gate_up, GELU, per-expert
/// `down_scale`, separate `router_x`) with the down dtype/quantizer swapped in — proves each
/// new mmq kernel (Q4_0/Q4_1/IQ4_NL/IQ4_XS) through the full GPU-resident batched routing
/// pipeline at rows=9 (ragged, non-64-aligned row tiles) and rows=256.
fn fused_down_parity_check(
    down_dtype: DType,
    quant_down: fn(&[f32]) -> Vec<u8>,
    dequant_down: fn(&[u8]) -> Vec<f32>,
    label: &str,
) {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 32usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let gelu = |z: f32| 0.5 * z * (1.0 + (0.797_884_6 * (z + 0.044715 * z * z * z)).tanh());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q4k(&gate_up), quant_down(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q4k(&guq), dequant_down(&dq));
    let dsb_bytes = bytemuck::cast_slice(&down_scale).to_vec();

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let rx: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.19) - 0.03).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let rxr = &rx[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], rxr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gus = e * 2 * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &xrq);
                        let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &xrq);
                        gelu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale * down_scale[e];
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let rxi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], down_dtype));
        let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
        g.push(Op::MoeFfn {
            x: xi,
            router_x: rxi,
            router: ri,
            gate_exps: gui,
            up_exps: gui, // fused: same handle, never read
            down_exps: di,
            in_scale: None,
            down_scale: Some(dsi),
            fused_gate_up: true,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Gelu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gub = mk(&guq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let dsb = mk(&dsb_bytes, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(rxi, rxb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gui, gub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(dsi, dsb.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched fused {label}-down moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Q4_0 as the down bank: symmetric trivial family member — exercises
/// `native_gemm_mmq_q4_0_xp`/`_xp32` and confirms `mmq_ok`/`down_needs_sact` (false) handle it.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_0_down_matches_host() {
    fused_down_parity_check(DType::Q4_0, q4_0, deq_q4_0, "q4_0");
}

/// Q4_1 as the down bank: min-carrying (Q5_1's pattern minus the highbit) — exercises
/// `native_gemm_mmq_q4_1_xp`/`_xp32`'s `sact` binding and confirms `down_needs_sact` (true).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_q4_1_down_matches_host() {
    fused_down_parity_check(DType::Q4_1, q4_1, deq_q4_1, "q4_1");
}

/// IQ4_NL as the down bank: codebook, symmetric — exercises
/// `native_gemm_mmq_iq4_nl_xp`/`_xp32`'s `kv_iq4nl` lookup-then-dp4a path.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_nl_down_matches_host() {
    fused_down_parity_check(DType::Iq4Nl, iq4_nl, deq_iq4_nl, "iq4_nl");
}

/// IQ4_XS as the down bank: codebook + Q4_K-shaped superblock, symmetric — exercises
/// `native_gemm_mmq_iq4_xs_xp`/`_xp32`'s sub-block `ls-32` scale + `kv_iq4nl` lookup. Real-model
/// relevance: unsloth's Qwen3.6-35B-A3B-UD-IQ3_S GGUF mixes IQ4_XS into most gate/up banks.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_iq4_xs_down_matches_host() {
    fused_down_parity_check(DType::Iq4Xs, iq4_xs, deq_iq4_xs, "iq4_xs");
}

/// Batched split-gate MoeFfn in Llama-4-Scout's actual shipped shape: gate=Q2_K, up=Q2_K
/// (min-carrying, but its 16-elem sub-block is HALF the activation's 32-elem `sact`
/// granularity, so it self-computes its own Σx in-shader instead of binding `sact` — see
/// `native_gemm_mmq_q2_k.comp`'s doc; exercises that kernel for BOTH gate/up roles at once),
/// down=Q3_K (symmetric, no min at all, no `sact` — exercises the new
/// `native_gemm_mmq_q3_k_xp` kernel and confirms `mmq_ok`/`down_needs_sact` handle it
/// correctly). SiLU, split gate/up (llama4's `dual_moe()` is false), separate `router_x`
/// unused (bound to `x`, matching qwen3moe/llama4's convention). Host reference structure
/// mirrors `moe_ffn_batched_split_q5k_gate_up_matches_host`; 0.3x amplitude damping for the
/// same int8-activation-quant conditioning reason. An earlier version of this kernel had a
/// real bug here, caught by an isolated single-expert diagnostic during development: Q2_K's
/// min term tried to reuse the shared 32-wide `sact` buffer, which silently mixed in the
/// wrong half's activation sum — fixed by computing the 16-wide sum in-shader from the
/// already-staged int8 codes instead.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_split_q2_k_q3_k_scout_shape_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let silu = |z: f32| z / (1.0 + (-z).exp());
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.017) * 0.3)
        .collect();
    let up: Vec<f32> = (0..n_expert * nff * ne)
        .map(|i| f(i, 0.023) * 0.3)
        .collect();
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q2_k(&gate), q2_k(&up), q3_k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q2_k(&gq), deq_q2_k(&uq), deq_q3_k(&dq));

    for &rows in &[9usize, 256usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
            let psum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= psum);
            let mut idx: Vec<usize> = (0..n_expert).collect();
            idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
            idx.truncate(n_used);
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            let xrq = deq_q8(&q8_0(xr));
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], &xrq);
                        silu(g) * u
                    })
                    .collect();
                let actvq = deq_q8(&q8_0(&actv));
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q2K));
        let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q3K));
        let yi = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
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
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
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
        let mk = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
        let rb = mk(&rq, BufferUsage::Weights);
        let gb = mk(&gq, BufferUsage::Weights);
        let ub = mk(&uq, BufferUsage::Weights);
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        bind.bind(ui, ub.as_ref());
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        be_.execute(plan.as_ref(), &bind).unwrap();
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 2e-2,
                "batched split q2_k/q3_k (Scout shape) moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}
