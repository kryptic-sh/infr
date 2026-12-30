//! Small-m expert FFN parity with the host.

use super::moe_precision::moe_precision;
use super::quant_blocks::{deq_q4k, deq_q5k, deq_q8, q4k, q5k, q8_0};
use super::*;

/// A one-op `MoeFfn` graph (Q8_0 router + stacked experts, split gate/up, unscaled — qwen3moe's
/// exact shape) through the seam must match a host reference that mirrors the CPU `Op::MoeFfn`
/// interpreter on the SAME q8-rounded weights: router softmax → top-`n_used` → per-expert
/// SwiGLU → weighted (×scale) accumulate. Runs rows=1 (decode) and rows=4 (a small prefill
/// chunk, e.g. `pp4`) — both ≤ `moe_small_m_threshold()`, so `gate`/`up` being Q8_0 (not
/// Q4_K) doesn't matter here: this exercises only the small-m fast path either way, covering
/// `linear_native_id_multi`'s multi-row widening and (unlike
/// `moe_ffn_batched_fused_scaled_matches_host`, which only exercises the SCALED accumulate at
/// multi-row) the plain `moe_accumulate`'s `rows` generalization. Q8_0 gate/up IS also
/// eligible for the BATCHED path above threshold since the `matmul_mmq_experts` dtype
/// widening — see `moe_ffn_batched_split_q5k_gate_up_matches_host` for that coverage. The
/// precision report files the router and the expert GEMVs under their parts, consistently
/// ([`moe_precision()`]).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_graph_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    be_.record_precision();
    be_.op_phase(infr_core::precision::Phase::Decode);
    // ne/nff = 32 is the native-block K floor, not an arbitrary small number: the expert
    // id-GEMV decodes whole 32-element sub-blocks (`nsub = in_f/32`), and the recorder's
    // `Recorder::native_k_fits` refuses anything below or off that grid. See
    // `id_gemv_multi_rejects_sub_block_in_f` (infr-vulkan tests) for what the unguarded
    // dispatch used to return instead.
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
    // Distinct per-expert router rows so top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    // Host reference uses the dequantized (q8-rounded) weights — same values the GPU reads.
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            // router logits → softmax over all experts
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
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                        let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                        silu(g) * u
                    })
                    .collect();
                let w_e = probs[e] / wsum * scale;
                for i in 0..ne {
                    want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
                }
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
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
                (got[i] - want[i]).abs() < 3e-3,
                "moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
        // Every execute lowers the MoeFfn again, binding a placeholder in the absent
        // `exp_probs_b` slot. The weight arena never rewinds, so a placeholder taken from it
        // would grow it on every pass.
        let arena_bytes = || -> u64 {
            be_.bda_weight_arena
                .lock()
                .unwrap()
                .as_ref()
                .map_or(0, |a| a.blocks.iter().map(|b| b.cursor).sum())
        };
        let before = arena_bytes();
        for _ in 0..3 {
            be_.execute(plan.as_ref(), &bind).unwrap();
        }
        assert_eq!(
            arena_bytes(),
            before,
            "re-executing a MoeFfn plan grew the weight arena (rows={rows})"
        );
    }
    moe_precision(&be_, infr_core::precision::Phase::Decode);
}

/// diffusion-gemma's `MoeFfn` shape: a SEPARATE `router_x` (not `x`), a FUSED `gate_up_exps`
/// tensor (gate rows first, up rows second per expert), and a per-expert `down_scale`. Same
/// host-reference-vs-seam structure as `moe_ffn_graph_matches_host`, extended for the three
/// new fields (see `docs/models/diffusion-gemma.md` and the `Op::MoeFfn` doc comment).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_fused_scaled_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let scale = 1.0f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5; // deterministic weight/act filler
    let x: Vec<f32> = (0..ne).map(|i| f(i, 0.11) + 0.05).collect();
    // A DIFFERENT router input row — if the seam mistakenly routed on `x`, the top-k pick
    // (and hence the whole output) would diverge from this host reference.
    let rx: Vec<f32> = (0..ne).map(|i| f(i, 0.19) - 0.03).collect();
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // Fused gate|up: per-expert [2*nff, ne], gate rows first, up rows second.
    let gate_up: Vec<f32> = (0..n_expert * 2 * nff * ne).map(|i| f(i, 0.017)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.1 * e as f32).collect();
    let (rq, guq, dq) = (q8_0(&router), q8_0(&gate_up), q8_0(&down));
    let (rd, gud, dd) = (deq_q8(&rq), deq_q8(&guq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
    // router logits over rx (NOT x) → softmax over all experts
    let logits: Vec<f32> = (0..n_expert)
        .map(|e| dot(&rd[e * ne..(e + 1) * ne], &rx))
        .collect();
    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
    let psum: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= psum);
    let mut idx: Vec<usize> = (0..n_expert).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    idx.truncate(n_used);
    let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
    let mut want = vec![0f32; ne];
    for &e in &idx {
        let gus = e * 2 * nff * ne;
        let ds = e * ne * nff;
        let actv: Vec<f32> = (0..nff)
            .map(|j| {
                let g = dot(&gud[gus + j * ne..gus + (j + 1) * ne], &x);
                let u = dot(&gud[gus + (nff + j) * ne..gus + (nff + j + 1) * ne], &x);
                silu(g) * u
            })
            .collect();
        let w_e = probs[e] / wsum * scale * down_scale[e];
        for (i, wi) in want.iter_mut().enumerate() {
            *wi += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
        }
    }
    // graph
    let mut g = Graph::new();
    let xi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let rxi = g.input(TensorDesc::new(vec![1, ne], DType::F32));
    let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
    let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q8_0));
    let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
    let dsi = g.weight(TensorDesc::new(vec![n_expert], DType::F32));
    let yi = g.output(TensorDesc::new(vec![1, ne], DType::F32));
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
    let rxb = mk(bytemuck::cast_slice(&rx), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let gub = mk(&guq, BufferUsage::Weights);
    let db = mk(&dq, BufferUsage::Weights);
    let dsb = mk(bytemuck::cast_slice(&down_scale), BufferUsage::Weights);
    let yb = be_.alloc(ne * 4, BufferUsage::Activations).unwrap();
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
    let mut got = vec![0f32; ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    for i in 0..ne {
        assert!(
            (got[i] - want[i]).abs() < 3e-3,
            "moe_ffn (fused+scaled) mismatch at {i}: got {} want {}",
            got[i],
            want[i]
        );
    }
}

/// Small-m split `MoeFfn` with both per-expert `in_scale` and `down_scale` matches the host
/// reference.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_small_m_in_scale_and_down_scale_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 2usize, 32usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let in_scale: Vec<f32> = (0..n_expert).map(|e| 1.4 - 0.2 * e as f32).collect();
    let down_scale: Vec<f32> = (0..n_expert).map(|e| 0.7 + 0.15 * e as f32).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 2usize] {
        let int8_acts = rows > 1 && be_.caps().i8_dot && be_.tuning().moe_int8_experts;
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for r in 0..rows {
            let xr = &x[r * ne..(r + 1) * ne];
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
            let x_act = if int8_acts {
                deq_q8(&q8_0(xr))
            } else {
                xr.to_vec()
            };
            for &e in &idx {
                let gs = e * nff * ne;
                let ds = e * ne * nff;
                let actv: Vec<f32> = (0..nff)
                    .map(|j| {
                        let g = in_scale[e] * dot(&gd[gs + j * ne..gs + (j + 1) * ne], &x_act);
                        let u = in_scale[e] * dot(&ud[gs + j * ne..gs + (j + 1) * ne], &x_act);
                        silu(g) * u
                    })
                    .collect();
                let act_down = if int8_acts {
                    deq_q8(&q8_0(&actv))
                } else {
                    actv
                };
                let w_e = probs[e] / wsum * down_scale[e];
                for i in 0..ne {
                    want[r * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &act_down);
                }
            }
        }

        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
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
        let tol = if int8_acts { 3e-2 } else { 3e-3 };
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < tol,
                "small-m in_scale+down_scale rows={rows} mismatch at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// llama4's exact routing shape on the SMALL-m path: sigmoid gating, NO top-k renorm, top-1
/// (n_used=1), and weight-before-FFN (the routing weight scales the expert INPUT — folded into
/// the `silu_mul*_weight_before` activation dispatch, with no separate `moe_weight_scale`
/// dispatch; see its doc). Host reference mirrors the CPU `Op::MoeFfn` interpreter's llama4 arm
/// bit-for-bit (sigmoid prob, no renorm, weight applied to gate/up pre-activation, not
/// re-applied at the output). Runs rows=1 (decode) and rows=4 (small prefill chunk) — both
/// ≤ `moe_small_m_threshold()`, so this exercises ONLY the small-m fast path; the batched-path
/// counterpart is `moe_ffn_llama4_batched_matches_host`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_llama4_small_m_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    let (ne, n_expert, n_used, nff) = (32usize, 4usize, 1usize, 32usize);
    let scale = 1.3f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    let gate: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.017)).collect();
    let up: Vec<f32> = (0..n_expert * nff * ne).map(|i| f(i, 0.023)).collect();
    let down: Vec<f32> = (0..n_expert * ne * nff).map(|i| f(i, 0.029)).collect();
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let sigmoid = |z: f32| 1.0 / (1.0 + (-z).exp());
    let silu = |z: f32| z / (1.0 + (-z).exp());

    for &rows in &[1usize, 4usize] {
        let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) + 0.05).collect();
        let mut want = vec![0f32; rows * ne];
        for t in 0..rows {
            let xr = &x[t * ne..(t + 1) * ne];
            let logits: Vec<f32> = (0..n_expert)
                .map(|e| dot(&rd[e * ne..(e + 1) * ne], xr))
                .collect();
            // top-1 by raw logit — sigmoid is monotone, so this matches top-1-by-sigmoid-prob.
            let e = (0..n_expert)
                .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap())
                .unwrap();
            let w = sigmoid(logits[e]) * scale; // no renorm: raw prob × scale
            let gs = e * nff * ne;
            let ds = e * ne * nff;
            let actv: Vec<f32> = (0..nff)
                .map(|j| {
                    let g = dot(&gd[gs + j * ne..gs + (j + 1) * ne], xr);
                    let u = dot(&ud[gs + j * ne..gs + (j + 1) * ne], xr);
                    // weight-before: w scales gate/up BEFORE the activation.
                    silu(w * g) * (w * u)
                })
                .collect();
            for i in 0..ne {
                want[t * ne + i] = dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actv);
            }
        }
        // graph
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gi = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let ui = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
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
            "llama4 small-m MoE still dispatched moe_weight_scale: {built:?}"
        );
        assert!(
            built.contains(&"silu_mul_weight_before"),
            "llama4 small-m MoE did not fold weight_before into silu_mul_weight_before: {built:?}"
        );
        assert!(
            !built
                .iter()
                .any(|k| *k == "silu_mul" || *k == "silu_mul_q8"),
            "llama4 small-m MoE still built the unweighted SiLU activation: {built:?}"
        );
        for i in 0..rows * ne {
            assert!(
                (got[i] - want[i]).abs() < 3e-3,
                "llama4 small-m moe_ffn mismatch rows={rows} at {i}: got {} want {}",
                got[i],
                want[i]
            );
        }
    }
}

/// Small-batch `Op::MoeFfn` over resident Q4_K expert banks (`rows = 2, 4, 8`, split and fused
/// gate/up, Q4_K down) takes the int8 `dp4a` multi-row id-GEMV (`native_mmv_id_multi`) when
/// `caps.i8_dot && moe.int8_experts`, quantizing `x` once for gate/up and fusing each slot's
/// activation Q8 output into the down quantizer buffers (`silu_mul_q8` / `silu_mul_fused_q8`);
/// decode (`rows == 1`) and the paged small-batch arm stay on the f32 id-GEMV. The host
/// reference applies the same int8 activation rounding (`q8_0`/`deq_q8`) to the dequantized Q4_K
/// weights.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_small_m_q4k_int8_id_gemv_matches_host() {
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(&a, &b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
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
    let (rq, gq, uq, dq) = (q8_0(&router), q4k(&gate), q4k(&up), q4k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q4k(&gq), deq_q4k(&uq), deq_q4k(&dq));
    // Fused gate|up bank: per-expert [2*nff, ne], gate rows first, up rows second.
    let mut fused_w = vec![0f32; n_expert * 2 * nff * ne];
    for e in 0..n_expert {
        let gs = e * nff * ne;
        let fs = e * 2 * nff * ne;
        fused_w[fs..fs + nff * ne].copy_from_slice(&gate[gs..gs + nff * ne]);
        fused_w[fs + nff * ne..fs + 2 * nff * ne].copy_from_slice(&up[gs..gs + nff * ne]);
    }
    let guq = q4k(&fused_w);
    let gud = deq_q4k(&guq);

    for fused in [false, true] {
        for rows in [2usize, 4, 8] {
            let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(
                std::sync::Arc::new(crate::test_config()),
            )) else {
                return; // no GPU — self-skip
            };
            if !be_.caps().i8_dot {
                infr_testkit::note_skip(
                    &"moe_ffn_small_m_q4k_int8_id_gemv_matches_host: no int8 dot here",
                );
                return;
            }
            let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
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
                idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                idx.truncate(n_used);
                let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                let xq = deq_q8(&q8_0(xr));
                for &e in &idx {
                    let gs = e * 2 * nff * ne;
                    let gss = e * nff * ne;
                    let ds = e * ne * nff;
                    let actv: Vec<f32> = (0..nff)
                        .map(|j| {
                            let (g, u) = if fused {
                                (
                                    dot(&gud[gs + j * ne..gs + (j + 1) * ne], &xq),
                                    dot(&gud[gs + (nff + j) * ne..gs + (nff + j + 1) * ne], &xq),
                                )
                            } else {
                                (
                                    dot(&gd[gss + j * ne..gss + (j + 1) * ne], &xq),
                                    dot(&ud[gss + j * ne..gss + (j + 1) * ne], &xq),
                                )
                            };
                            silu(g) * u
                        })
                        .collect();
                    let actvq = deq_q8(&q8_0(&actv));
                    let w_e = probs[e] / wsum * scale;
                    for i in 0..ne {
                        want[t * ne + i] +=
                            w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                    }
                }
            }

            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![rows * ne], DType::F32));
            let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let (gi, ui) = if fused {
                let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q4K));
                (gui, gui)
            } else {
                (
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K)),
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q4K)),
                )
            };
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q4K));
            let yi = g.output(TensorDesc::new(vec![rows * ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: ri,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                in_scale: None,
                down_scale: None,
                fused_gate_up: fused,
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
            let gb = mk(if fused { &guq } else { &gq }, BufferUsage::Weights);
            let ub = (!fused).then(|| mk(&uq, BufferUsage::Weights));
            let db = mk(&dq, BufferUsage::Weights);
            let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(ri, rb.as_ref());
            bind.bind(gi, gb.as_ref());
            if let Some(ub) = &ub {
                bind.bind(ui, ub.as_ref());
            }
            bind.bind(di, db.as_ref());
            bind.bind(yi, yb.as_ref());
            be_.execute(plan.as_ref(), &bind).unwrap();
            let built = be_.built_kernel_names();
            assert!(
                built.iter().any(|k| k.starts_with("native_mmv_idm_q4k")),
                "fused={fused} rows={rows}: the small-m Q4_K MoE did not build \
                 native_mmv_idm_q4k: {built:?}"
            );
            assert!(
                !built.iter().any(|k| k.starts_with("native_idm_")),
                "fused={fused} rows={rows}: the small-m Q4_K MoE built the f32 \
                 native_idm_ id-GEMV instead of native_mmv_idm_q4k: {built:?}"
            );
            let fused_act = if fused {
                "silu_mul_fused_q8"
            } else {
                "silu_mul_q8"
            };
            assert!(
                built.contains(&fused_act),
                "fused={fused} rows={rows}: the small-m Q4_K MoE did not fuse the activation's \
                 Q8 output into {fused_act}: {built:?}"
            );
            assert!(
                !built.contains(&"silu_mul") && !built.contains(&"silu_mul_fused"),
                "fused={fused} rows={rows}: the small-m Q4_K MoE still built the f32 activation: \
                 {built:?}"
            );
            let mut got = vec![0f32; rows * ne];
            be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert!(
                want.iter().any(|v| v.abs() > 1e-3),
                "fused={fused} rows={rows}: reference is ~zero"
            );
            for i in 0..rows * ne {
                assert!(
                    (got[i] - want[i]).abs() < 3e-2,
                    "small-m Q4_K int8 moe_ffn mismatch fused={fused} rows={rows} at {i}: \
                     got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

/// Small-batch `Op::MoeFfn` over resident Q5_K expert banks (`rows = 2, 4, 8`, split and fused
/// gate/up, Q5_K down) takes the int8 `dp4a` multi-row id-GEMV (`native_mmv_idm_q5k`) when
/// `caps.i8_dot && moe.int8_experts`, quantizing `x` once for gate/up and fusing each slot's
/// activation Q8 output into the down quantizer buffers (`silu_mul_q8` / `silu_mul_fused_q8`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_small_m_q5k_int8_id_gemv_matches_host() {
    let (ne, n_expert, n_used, nff) = (256usize, 4usize, 2usize, 256usize);
    let scale = 1.1f32;
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(&a, &b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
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
    let (rq, gq, uq, dq) = (q8_0(&router), q5k(&gate), q5k(&up), q5k(&down));
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q5k(&gq), deq_q5k(&uq), deq_q5k(&dq));
    let mut fused_w = vec![0f32; n_expert * 2 * nff * ne];
    for e in 0..n_expert {
        let gs = e * nff * ne;
        let fs = e * 2 * nff * ne;
        fused_w[fs..fs + nff * ne].copy_from_slice(&gate[gs..gs + nff * ne]);
        fused_w[fs + nff * ne..fs + 2 * nff * ne].copy_from_slice(&up[gs..gs + nff * ne]);
    }
    let guq = q5k(&fused_w);
    let gud = deq_q5k(&guq);

    for fused in [false, true] {
        for rows in [2usize, 4, 8] {
            let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(
                std::sync::Arc::new(crate::test_config()),
            )) else {
                return;
            };
            if !be_.caps().i8_dot {
                infr_testkit::note_skip(
                    &"moe_ffn_small_m_q5k_int8_id_gemv_matches_host: no int8 dot here",
                );
                return;
            }
            let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.2 + 0.01).collect();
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
                idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                idx.truncate(n_used);
                let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                let xq = deq_q8(&q8_0(xr));
                for &e in &idx {
                    let gs = e * 2 * nff * ne;
                    let gss = e * nff * ne;
                    let ds = e * ne * nff;
                    let actv: Vec<f32> = (0..nff)
                        .map(|j| {
                            let (g, u) = if fused {
                                (
                                    dot(&gud[gs + j * ne..gs + (j + 1) * ne], &xq),
                                    dot(&gud[gs + (nff + j) * ne..gs + (nff + j + 1) * ne], &xq),
                                )
                            } else {
                                (
                                    dot(&gd[gss + j * ne..gss + (j + 1) * ne], &xq),
                                    dot(&ud[gss + j * ne..gss + (j + 1) * ne], &xq),
                                )
                            };
                            silu(g) * u
                        })
                        .collect();
                    let actvq = deq_q8(&q8_0(&actv));
                    let w_e = probs[e] / wsum * scale;
                    for i in 0..ne {
                        want[t * ne + i] +=
                            w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
                    }
                }
            }

            let mut g = Graph::new();
            let xi = g.input(TensorDesc::new(vec![rows * ne], DType::F32));
            let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let (gi, ui) = if fused {
                let gui = g.weight(TensorDesc::new(vec![n_expert, 2 * nff, ne], DType::Q5K));
                (gui, gui)
            } else {
                (
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q5K)),
                    g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q5K)),
                )
            };
            let di = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q5K));
            let yi = g.output(TensorDesc::new(vec![rows * ne], DType::F32));
            g.push(Op::MoeFfn {
                x: xi,
                router_x: xi,
                router: ri,
                gate_exps: gi,
                up_exps: ui,
                down_exps: di,
                in_scale: None,
                down_scale: None,
                fused_gate_up: fused,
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
            let gb = mk(if fused { &guq } else { &gq }, BufferUsage::Weights);
            let ub = (!fused).then(|| mk(&uq, BufferUsage::Weights));
            let db = mk(&dq, BufferUsage::Weights);
            let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
            let plan = be_.compile(&g).unwrap();
            let mut bind = Bindings::new();
            bind.bind(xi, xb.as_ref());
            bind.bind(ri, rb.as_ref());
            bind.bind(gi, gb.as_ref());
            if let Some(ub) = &ub {
                bind.bind(ui, ub.as_ref());
            }
            bind.bind(di, db.as_ref());
            bind.bind(yi, yb.as_ref());
            be_.execute(plan.as_ref(), &bind).unwrap();
            let built = be_.built_kernel_names();
            assert!(
                built.iter().any(|k| k.starts_with("native_mmv_idm_q5k")),
                "fused={fused} rows={rows}: the small-m Q5_K MoE did not build \
                 native_mmv_idm_q5k: {built:?}"
            );
            assert!(
                !built.iter().any(|k| k.starts_with("native_idm_")),
                "fused={fused} rows={rows}: the small-m Q5_K MoE built the f32 \
                 native_idm_ id-GEMV instead of native_mmv_idm_q5k: {built:?}"
            );
            let fused_act = if fused {
                "silu_mul_fused_q8"
            } else {
                "silu_mul_q8"
            };
            assert!(
                built.contains(&fused_act),
                "fused={fused} rows={rows}: the small-m Q5_K MoE did not fuse the activation's \
                 Q8 output into {fused_act}: {built:?}"
            );
            assert!(
                !built.contains(&"silu_mul") && !built.contains(&"silu_mul_fused"),
                "fused={fused} rows={rows}: the small-m Q5_K MoE still built the f32 activation: \
                 {built:?}"
            );
            let mut got = vec![0f32; rows * ne];
            be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
                .unwrap();
            assert!(
                want.iter().any(|v| v.abs() > 1e-3),
                "fused={fused} rows={rows}: reference is ~zero"
            );
            for i in 0..rows * ne {
                assert!(
                    (got[i] - want[i]).abs() < 3e-2,
                    "small-m Q5_K int8 moe_ffn mismatch fused={fused} rows={rows} at {i}: \
                     got {} want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}
