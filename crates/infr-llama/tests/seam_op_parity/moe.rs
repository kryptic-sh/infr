//! MoE routing: softmax, groups, bias and hash-routed experts.

use super::*;

/// Hand-written f32 reference for `Op::MoeFfn`'s DeepSeek V2/V3 selection path (rows=1, norm_w=true,
/// weight_before=false, SiLU, no down_scale, split gate/up), mirroring the CPU interpreter in
/// `crates/infr-cpu/src/exec/moe/ffn.rs` (`op_moe_ffn`): router matvec → `gating` probs → optional
/// `bias` added to a selection-only copy → optional group-limited routing (per-group top-2 score,
/// mask non-chosen groups to -inf) → descending top-`n_used` → renormalized weights × `scale` →
/// per-expert `silu(gate·x)·(up·x)` → `down·` accumulate in top-k order.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn moe_ref(
    x: &[f32],
    router: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    ne: usize,
    n_expert: usize,
    n_used: usize,
    n_ff_exp: usize,
    scale: f32,
    gating: MoeGating,
    bias: Option<&[f32]>,
    n_expert_groups: usize,
    n_expert_groups_used: usize,
) -> Vec<f32> {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let logits: Vec<f32> = (0..n_expert)
        .map(|e| dot(&router[e * ne..(e + 1) * ne], x))
        .collect();
    let probs: Vec<f32> = match gating {
        MoeGating::Softmax => softmax_ref(&logits),
        MoeGating::Sigmoid => logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
        MoeGating::SqrtSoftplus => logits
            .iter()
            .map(|&v| {
                let sp = if v > 20.0 {
                    v
                } else {
                    (1.0_f32 + v.exp()).ln()
                };
                sp.sqrt()
            })
            .collect(),
        MoeGating::SoftmaxWeight => logits.clone(),
    };
    // Selection-only copy: `bias` shifts top-k selection; the UNBIASED `probs` still drive weights.
    let sel: Vec<f32> = match bias {
        Some(b) => probs.iter().zip(b).map(|(&p, &bi)| p + bi).collect(),
        None => probs.clone(),
    };
    let idx = select_experts(sel, n_expert_groups, n_expert_groups_used, n_used);
    // norm_w: renormalize the selected (UNBIASED) probs to sum to 1, then scale.
    let sel_probs: Vec<f32> = if gating == MoeGating::SoftmaxWeight {
        let sel_logits: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
        softmax_ref(&sel_logits)
    } else {
        let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
        idx.iter().map(|&e| probs[e] / wsum).collect()
    };
    let mut out = vec![0f32; ne];
    for (&e, &p_e) in idx.iter().zip(&sel_probs) {
        // gate/up are [n_expert, n_ff_exp, ne], down is [n_expert, ne, n_ff_exp] (row-major).
        let gs = e * n_ff_exp * ne;
        let ds = e * ne * n_ff_exp;
        let actv: Vec<f32> = (0..n_ff_exp)
            .map(|j| {
                let g = dot(&gate[gs + j * ne..gs + (j + 1) * ne], x);
                let u = dot(&up[gs + j * ne..gs + (j + 1) * ne], x);
                let silu = |z: f32| z / (1.0 + (-z).exp());
                silu(g) * u
            })
            .collect();
        let w_e = p_e * scale;
        for i in 0..ne {
            out[i] += w_e * dot(&down[ds + i * n_ff_exp..ds + (i + 1) * n_ff_exp], &actv);
        }
    }
    out
}

/// The top-`n_used` experts by `scores` (descending), after group-limited routing when
/// `n_expert_groups > 1`: a group scores the sum of its top-2 `scores`, the top
/// `n_expert_groups_used` groups are kept and the rest masked to -inf (llama.cpp
/// `build_moe_ffn`). [`moe_ref`] passes the gated probabilities plus the bias; a test passes other
/// scores to show what a different selection rule would pick.
fn select_experts(
    mut sel: Vec<f32>,
    n_expert_groups: usize,
    n_expert_groups_used: usize,
    n_used: usize,
) -> Vec<usize> {
    let n_expert = sel.len();
    if n_expert_groups > 1 && n_expert_groups_used > 0 {
        let per = n_expert / n_expert_groups;
        let mut gscore = Vec::with_capacity(n_expert_groups);
        for g in 0..n_expert_groups {
            let mut best = [f32::NEG_INFINITY; 2];
            for &s in &sel[g * per..(g + 1) * per] {
                if s > best[0] {
                    best[1] = best[0];
                    best[0] = s;
                } else if s > best[1] {
                    best[1] = s;
                }
            }
            gscore.push(best[0] + best[1]);
        }
        let mut gidx: Vec<usize> = (0..n_expert_groups).collect();
        gidx.sort_by(|&a, &b| gscore[b].partial_cmp(&gscore[a]).unwrap());
        gidx.truncate(n_expert_groups_used);
        for g in 0..n_expert_groups {
            if !gidx.contains(&g) {
                for s in sel[g * per..(g + 1) * per].iter_mut() {
                    *s = f32::NEG_INFINITY;
                }
            }
        }
    }
    let mut idx: Vec<usize> = (0..n_expert).collect();
    idx.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap());
    idx.truncate(n_used);
    idx
}

/// The softmax probabilities of `logits` (shift by the max, divide by the sum), as [`moe_ref`]
/// and the CPU backend compute them.
fn softmax_ref(logits: &[f32]) -> Vec<f32> {
    let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
    let psum: f32 = p.iter().sum();
    p.iter().map(|v| v / psum).collect()
}

/// One renormalized, SiLU, split gate/up `Op::MoeFfn` routing case at rows = 1 and
/// ne = n_ff_exp = 32 (the Vulkan expert id-GEMV's floor; see `moe_sqrt_softplus_parity`), whose
/// router logits are `lead` (router row `e` is `lead[e]` on its first input and 0 elsewhere, the
/// input all ones): the CPU backend against [`moe_ref`], then Vulkan against the CPU when a GPU is
/// present.
fn moe_routing_parity(
    name: &str,
    gating: MoeGating,
    lead: &[f32],
    bias: Option<&[f32]>,
    groups: (usize, usize),
    n_used: usize,
) {
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_ff_exp) = (32usize, lead.len(), 32usize);
    let mut g = Graph::new();
    let x = g.input(f32d(ne));
    let router_x = g.input(f32d(ne));
    let router = g.weight(f32d(n_expert * ne));
    let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
    let exp_probs_b = bias.map(|_| g.weight(f32d(n_expert)));
    let dst = g.output(f32d(ne));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: n_ff_exp as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: groups.0 as u32,
        n_expert_groups_used: groups.1 as u32,
        swiglu_clamp: None,
        expert_ids: None,
    });
    let xi = [1.0f32; 32];
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    let gi = synth(n_expert * n_ff_exp * ne, 21);
    let ui = synth(n_expert * n_ff_exp * ne, 22);
    let di = synth(n_expert * ne * n_ff_exp, 23);
    let ins = [(x, &xi[..]), (router_x, &xi[..])];
    let mut ws = vec![
        (router, &ri[..]),
        (gate_exps, &gi[..]),
        (up_exps, &ui[..]),
        (down_exps, &di[..]),
    ];
    if let (Some(id), Some(b)) = (exp_probs_b, bias) {
        ws.push((id, b));
    }
    let c = run(&cpu, &g, &ins, &ws, dst, ne);
    let reference = moe_ref(
        &xi, &ri, &gi, &ui, &di, ne, n_expert, n_used, n_ff_exp, 1.0, gating, bias, groups.0,
        groups.1,
    );
    let e = maxerr(&c, &reference);
    println!("MoeFfn({name}) cpu-vs-ref max_err={e:e}");
    assert!(
        e < 1e-4,
        "MoeFfn {name} diverges from reference: max_err={e:e}"
    );
    if let Some(vk) = gpu() {
        let v = run(&vk, &g, &ins, &ws, dst, ne);
        let e = maxerr(&c, &v);
        println!("MoeFfn({name}) cpu-vs-vulkan max_err={e:e}");
        assert!(e < 1e-3, "MoeFfn {name} diverges on Vulkan: max_err={e:e}");
    }
}

/// Softmax gating with a router bias (ERNIE 4.5 MoE's router): the bias is added to the softmax
/// PROBABILITY for selection (llama.cpp `selection_probs = ggml_add(probs, exp_probs_b)`), whose
/// scale the whole row sets, not to the logit. Logits 3.0 … 0.7 give probabilities 0.375 … 0.038;
/// a +0.45 / +0.40 bias on experts 4 and 5 lifts their selection scores to 0.501 / 0.446, past
/// expert 0's 0.375, so the reference selects {4, 5}, while adding the same bias to the logits
/// (1.45, 1.30 against 3.0 and 2.5) would select {0, 1}. Both selections are asserted on the
/// reference's own arithmetic, so the data cannot drift into a case the rule does not decide. The
/// weights still come from the unbiased probabilities of 4 and 5, renormalized.
#[test]
fn moe_softmax_bias_parity() {
    let lead = [3.0f32, 2.5, 2.0, 1.5, 1.0, 0.9, 0.8, 0.7];
    let bias = [0.0f32, 0.0, 0.0, 0.0, 0.45, 0.40, 0.0, 0.0];
    let biased = |s: Vec<f32>| -> Vec<f32> { s.iter().zip(&bias).map(|(a, b)| a + b).collect() };
    assert_eq!(select_experts(biased(softmax_ref(&lead)), 0, 0, 2), [4, 5]);
    assert_eq!(select_experts(biased(lead.to_vec()), 0, 0, 2), [0, 1]);
    moe_routing_parity(
        "softmax+bias",
        MoeGating::Softmax,
        &lead,
        Some(&bias),
        (0, 0),
        2,
    );
}

/// Softmax gating with group-limited routing and no bias: a group scores the sum of its top-2
/// selection PROBABILITIES (llama.cpp `build_moe_ffn` sums `selection_probs`). Group 0 holds
/// logits 3.0 and 0.0, group 1 holds 2.0 and 1.9: by probability group 0 wins (20.1 + 1.0 against
/// 7.4 + 6.7, in units of the shared denominator), by logit sum group 1 would (3.0 against 3.9).
/// With one group kept and two experts used, the reference selects {0, 1} and the logit rule
/// {2, 3}; both are asserted on the reference's arithmetic.
#[test]
fn moe_softmax_groups_parity() {
    let lead = [3.0f32, 0.0, 2.0, 1.9];
    assert_eq!(select_experts(softmax_ref(&lead), 2, 1, 2), [0, 1]);
    assert_eq!(select_experts(lead.to_vec(), 2, 1, 2), [2, 3]);
    moe_routing_parity("softmax+groups", MoeGating::Softmax, &lead, None, (2, 1), 2);
}

/// Shared helper for `MoeGating::SoftmaxWeight` parity (CPU vs host reference, and optional
/// Vulkan vs CPU), with or without `exp_probs_b` and with configurable `scale`.
fn run_moe_softmax_weight_case(
    name: &str,
    lead: &[f32],
    bias: Option<&[f32]>,
    scale: f32,
    vk: Option<&dyn Backend>,
) {
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used, n_ff_exp) = (32usize, lead.len(), 2usize, 32usize);
    let mut g = Graph::new();
    let x = g.input(f32d(ne));
    let router_x = g.input(f32d(ne));
    let router = g.weight(f32d(n_expert * ne));
    let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
    let exp_probs_b = bias.map(|_| g.weight(f32d(n_expert)));
    let dst = g.output(f32d(ne));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: n_ff_exp as u32,
        scale,
        act: Activation::Silu,
        gating: MoeGating::SoftmaxWeight,
        norm_w: false,
        weight_before: false,
        ep_band: None,
        exp_probs_b,
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        swiglu_clamp: None,
        expert_ids: None,
    });

    let xi = [1.0f32; 32];
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    let gi = synth(n_expert * n_ff_exp * ne, 31);
    let ui = synth(n_expert * n_ff_exp * ne, 32);
    let di = synth(n_expert * ne * n_ff_exp, 33);
    let ins = [(x, &xi[..]), (router_x, &xi[..])];
    let mut ws = vec![
        (router, &ri[..]),
        (gate_exps, &gi[..]),
        (up_exps, &ui[..]),
        (down_exps, &di[..]),
    ];
    if let (Some(id), Some(b)) = (exp_probs_b, bias) {
        ws.push((id, b));
    }
    let c = run(&cpu, &g, &ins, &ws, dst, ne);
    let reference = moe_ref(
        &xi,
        &ri,
        &gi,
        &ui,
        &di,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        scale,
        MoeGating::SoftmaxWeight,
        bias,
        0,
        0,
    );
    let e = maxerr(&c, &reference);
    println!("MoeFfn({name}) cpu-vs-ref max_err={e:e}");
    assert!(
        e < 1e-4,
        "MoeFfn {name} diverges from reference: max_err={e:e}"
    );
    if let Some(vk) = vk {
        let v = run(vk, &g, &ins, &ws, dst, ne);
        let e = maxerr(&c, &v);
        println!("MoeFfn({name}) cpu-vs-vulkan max_err={e:e}");
        assert!(e < 1e-3, "MoeFfn {name} diverges on Vulkan: max_err={e:e}");
    }
}

/// `MoeGating::SoftmaxWeight` (zonos3): top-k selection ranks raw unbiased logits + `exp_probs_b`,
/// then weights are softmax over ONLY the `n_used` selected unbiased logits (with `norm_w = false`).
/// Bias +2.0 on experts 2 and 3 makes selection pick {2, 3} (while unbiased logits pick {0, 1}),
/// and weights come from `softmax([0.8, 0.6])`, not `softmax([2.8, 2.6, ...])` or all 4 logits.
#[test]
fn moe_softmax_weight_bias_parity() {
    let lead = [1.8f32, 1.4, 0.8, 0.6];
    let bias = [0.0f32, 0.0, 2.0, 2.0];
    let biased: Vec<f32> = lead.iter().zip(&bias).map(|(a, b)| a + b).collect();
    assert_eq!(select_experts(biased, 0, 0, 2), [2, 3]);
    assert_eq!(select_experts(lead.to_vec(), 0, 0, 2), [0, 1]);
    let vk = gpu();
    let vk_ref = vk.as_ref().map(|b| b as &dyn Backend);
    run_moe_softmax_weight_case("softmax-weight+bias", &lead, Some(&bias), 1.0, vk_ref);
    run_moe_softmax_weight_case("softmax-weight-unbiased", &lead, None, 1.5, vk_ref);
}

/// Vulkan GPU parity for `MoeGating::SoftmaxWeight` (`Op::MoeFfn` with and without `exp_probs_b`,
/// plus `Op::MoeRoute`), verifying exact expert selection and top-k-only softmax weights on GPU.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_softmax_weight_vulkan_parity() {
    let Some(vk) = infr_testkit::gpu_or_skip_noted(infr_vulkan::VulkanBackend::new()) else {
        return;
    };
    let lead = [1.8f32, 1.4, 0.8, 0.6];
    let bias = [0.0f32, 0.0, 2.0, 2.0];
    run_moe_softmax_weight_case("softmax-weight+bias", &lead, Some(&bias), 1.0, Some(&vk));
    run_moe_softmax_weight_case("softmax-weight-unbiased", &lead, None, 1.5, Some(&vk));

    // Also verify `Op::MoeRoute` with `MoeGating::SoftmaxWeight` selects the exact same expert ids.
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used) = (32usize, lead.len(), 2usize);
    let mut g = Graph::new();
    let rx = g.input(f32d(ne));
    let router = g.weight(f32d(n_expert * ne));
    let exp_probs_b = g.weight(f32d(n_expert));
    let dst_ids = g.output(TensorDesc::new(vec![1, n_used], DType::I32));
    g.push(Op::MoeRoute {
        router_x: rx,
        router,
        exp_probs_b: Some(exp_probs_b),
        router_b: None,
        dst_ids,
        dst_scores: None,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        gating: MoeGating::SoftmaxWeight,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
    });
    let xi = [1.0f32; 32];
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    let ins = [(rx, &xi[..])];
    let ws = [(router, &ri[..]), (exp_probs_b, &bias[..])];
    let c_ids: Vec<u32> = run(&cpu, &g, &ins, &ws, dst_ids, n_used)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let v_ids: Vec<u32> = run(&vk, &g, &ins, &ws, dst_ids, n_used)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(c_ids, vec![2, 3], "CPU MoeRoute(SoftmaxWeight) ids");
    assert_eq!(v_ids, c_ids, "Vulkan MoeRoute(SoftmaxWeight) ids");
}

/// `Op::MoeFfn` with DeepSeek V4 gating — `MoeGating::SqrtSoftplus` (`sqrt(softplus(logit))`,
/// including the `v > 20` softplus shortcut branch): CPU backend vs a hand-written f32 reference,
/// plus a CPU-vs-Vulkan cross-check when a GPU is present. V2-Lite (the only real deepseek model
/// exercised here) uses plain softmax, so this gating path has never run in any model test.
/// ne/n_ff_exp = 32 (not tiny): the Vulkan expert id-GEMV decodes 32-element sub-blocks, which is
/// a hard floor the dispatch now asserts — smaller dims panic instead of cross-checking against a
/// silent all-zero GPU output.
#[test]
fn moe_sqrt_softplus_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // ne/n_ff_exp ≥ 32: the Vulkan expert id-GEMV decodes 32-element sub-blocks
    // (`nsub = in_f/32`). Below that the dispatch is refused outright by the recorder's
    // `Recorder::native_k_fits` guard; before that guard it was a silent all-zero no-op
    let (ne, n_expert, n_used, n_ff_exp) = (32usize, 6usize, 2usize, 32usize);
    let mut g = Graph::new();
    let x = g.input(f32d(ne));
    let router_x = g.input(f32d(ne)); // the router's own row handle; bound data == `x`'s
    let router = g.weight(f32d(n_expert * ne));
    let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
    let dst = g.output(f32d(ne));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: n_ff_exp as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::SqrtSoftplus,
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
    });
    // Router rows = lead[e] * [1, 0, 0, …] → logits (x = 1) are [24, 1, 0.75, 0.5, -1.5, -1.0]:
    // expert 0's logit 24 > 20 exercises the softplus shortcut (`sp = v`), the rest take the exact
    // `ln(1 + exp(v))` branch. All logits distinct → top-2 (experts 0, 1) is unambiguous.
    let lead = [24.0f32, 1.0, 0.75, 0.5, -1.5, -1.0];
    let xi = [1.0f32; 32];
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    let gi = synth(n_expert * n_ff_exp * ne, 12);
    let ui = synth(n_expert * n_ff_exp * ne, 13);
    let di = synth(n_expert * ne * n_ff_exp, 14);
    let ins = [(x, &xi[..]), (router_x, &xi[..])];
    let ws = [
        (router, &ri[..]),
        (gate_exps, &gi[..]),
        (up_exps, &ui[..]),
        (down_exps, &di[..]),
    ];
    let c = run(&cpu, &g, &ins, &ws, dst, ne);
    let reference = moe_ref(
        &xi,
        &ri,
        &gi,
        &ui,
        &di,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        1.0,
        MoeGating::SqrtSoftplus,
        None,
        0,
        0,
    );
    let e = maxerr(&c, &reference);
    println!("MoeFfn(sqrt-softplus) cpu-vs-ref max_err={e:e}");
    assert!(
        e < 1e-4,
        "MoeFfn sqrt-softplus diverges from reference: max_err={e:e}"
    );
    if let Some(vk) = gpu() {
        let v = run(&vk, &g, &ins, &ws, dst, ne);
        let e = maxerr(&c, &v);
        println!("MoeFfn(sqrt-softplus) cpu-vs-vulkan max_err={e:e}");
        assert!(
            e < 1e-3,
            "MoeFfn sqrt-softplus diverges on Vulkan: max_err={e:e}"
        );
    }
}

/// `Op::MoeFfn` with the DeepSeek V3 selection path — the `exp_probs_b` router bias (added to the
/// SELECTION scores only; the unbiased probs still drive the routing weights) plus group-limited
/// routing (`n_expert_groups`/`n_expert_groups_used`, per-group top-2 score, non-chosen groups
/// masked out): CPU backend vs a hand-written f32 reference, plus a CPU-vs-Vulkan cross-check when
/// a GPU is present. V2-Lite uses no bias and no groups, so neither feature has ever run in a model
/// test. ne/n_ff_exp = 32 (not tiny): the Vulkan expert id-GEMV decodes 32-element sub-blocks,
/// which is a hard floor the dispatch now asserts — smaller dims panic instead of cross-checking
/// against a silent all-zero GPU output.
#[test]
fn moe_groups_bias_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    // ne/n_ff_exp ≥ 32: the Vulkan expert id-GEMV decodes 32-element sub-blocks
    // (`nsub = in_f/32`). Below that the dispatch is refused outright by the recorder's
    // `Recorder::native_k_fits` guard; before that guard it was a silent all-zero no-op
    let (ne, n_expert, n_used, n_ff_exp) = (32usize, 8usize, 2usize, 32usize);
    let mut g = Graph::new();
    let x = g.input(f32d(ne));
    let router_x = g.input(f32d(ne));
    let router = g.weight(f32d(n_expert * ne));
    let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
    let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
    let exp_probs_b = g.weight(f32d(n_expert));
    let dst = g.output(f32d(ne));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: n_ff_exp as u32,
        scale: 1.0,
        act: Activation::Silu,
        gating: MoeGating::Sigmoid,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: Some(exp_probs_b),
        router_b: None,
        gate_exps_b: None,
        up_exps_b: None,
        down_exps_b: None,
        n_expert_groups: 2,
        n_expert_groups_used: 1,
        swiglu_clamp: None,
        expert_ids: None,
    });
    // Group 0 (experts 0-3, sigmoid of logits 3.0/2.5/2.0/1.5) has the higher unbiased probs and
    // would win top-k (group score 1.877 vs 1.442); group 1 (experts 4-7, logits 1.0/0.9/0.8/0.7)
    // gets a +0.6 bias per expert so the biased selection picks group 1 and experts 4/5 instead.
    // The data is chosen so the two candidate semantics DISAGREE: under probs+bias (llama.cpp
    // `selection_probs = ggml_add(probs, exp_probs_b)` and the CPU) group 1 wins (2.642 > 1.877),
    // while under the old shader's logits+bias group 0 wins (5.5 > 3.1) — so this test FAILS on a
    // shader that biases raw logits, and passes only when the bias is added to the gated probs.
    // The reference output also pins that the UNBIASED probs still drive the weights. All 8 sel
    // values (and both per-group top-2 pairs) are distinct, so the group score and final top-2
    // are unambiguous.
    let xi = [1.0f32; 32];
    let lead = [3.0f32, 2.5, 2.0, 1.5, 1.0, 0.9, 0.8, 0.7];
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    let bi = [0.0f32, 0.0, 0.0, 0.0, 0.6, 0.6, 0.6, 0.6];
    let gi = synth(n_expert * n_ff_exp * ne, 15);
    let ui = synth(n_expert * n_ff_exp * ne, 16);
    let di = synth(n_expert * ne * n_ff_exp, 17);
    let ins = [(x, &xi[..]), (router_x, &xi[..])];
    let ws = [
        (router, &ri[..]),
        (gate_exps, &gi[..]),
        (up_exps, &ui[..]),
        (down_exps, &di[..]),
        (exp_probs_b, &bi[..]),
    ];
    let c = run(&cpu, &g, &ins, &ws, dst, ne);
    let reference = moe_ref(
        &xi,
        &ri,
        &gi,
        &ui,
        &di,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        1.0,
        MoeGating::Sigmoid,
        Some(&bi),
        2,
        1,
    );
    let e = maxerr(&c, &reference);
    println!("MoeFfn(groups+bias) cpu-vs-ref max_err={e:e}");
    assert!(
        e < 1e-4,
        "MoeFfn groups+bias diverges from reference: max_err={e:e}"
    );
    if let Some(vk) = gpu() {
        let v = run(&vk, &g, &ins, &ws, dst, ne);
        let e = maxerr(&c, &v);
        println!("MoeFfn(groups+bias) cpu-vs-vulkan max_err={e:e}");
        assert!(
            e < 1e-3,
            "MoeFfn groups+bias diverges on Vulkan: max_err={e:e}"
        );
    }
}

/// Hand-written f64 reference for a hash-routed / clamped `Op::MoeFfn`, written from
/// `deepseek4.cpp`'s MoE block plus `llm_graph_context::build_moe_ffn` (llama.cpp
/// `src/llama-graph.cpp`), NOT transcribed from infr's CPU arm.
///
/// `expert_ids = Some(ids)` is llama.cpp's `selected_experts_in`. Read off `build_moe_ffn`: the
/// router matmul STILL runs and the gating function still produces `probs`; only `ggml_argsort_top_k`
/// (and the `selection_probs` it consumes) is skipped. The routing weights stay
/// `ggml_get_rows(probs, selected_experts)` — the ROUTER's probability at each hash-chosen expert —
/// then `norm_w` renormalizes over the selected set and `w_scale` scales. They are NOT uniform.
#[expect(
    clippy::too_many_arguments,
    reason = "a host reference takes the op's inputs and shape one by one"
)]
fn moe_v4_ref(
    x: &[f32],
    router: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    ne: usize,
    n_expert: usize,
    n_used: usize,
    n_ff_exp: usize,
    scale: f64,
    expert_ids: Option<&[usize]>,
    swiglu_clamp: Option<f64>,
) -> Vec<f64> {
    let rows = x.len() / ne;
    let dot = |w: &[f32], v: &[f64]| w.iter().zip(v).map(|(a, b)| *a as f64 * b).sum::<f64>();
    let mut out = vec![0f64; rows * ne];
    for row in 0..rows {
        let xr: Vec<f64> = x[row * ne..(row + 1) * ne]
            .iter()
            .map(|&v| v as f64)
            .collect();
        // Router logits → sqrt(softplus) probs (V4's mandatory gating).
        let probs: Vec<f64> = (0..n_expert)
            .map(|e| {
                let l = dot(&router[e * ne..(e + 1) * ne], &xr);
                (1.0 + l.exp()).ln().sqrt()
            })
            .collect();
        let idx: Vec<usize> = match expert_ids {
            Some(ids) => ids[row * n_used..(row + 1) * n_used].to_vec(),
            None => {
                let mut i: Vec<usize> = (0..n_expert).collect();
                i.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
                i.truncate(n_used);
                i
            }
        };
        let wsum: f64 = idx.iter().map(|&e| probs[e]).sum::<f64>().max(1e-20);
        for &e in &idx {
            let gs = e * n_ff_exp * ne;
            let ds = e * ne * n_ff_exp;
            let actv: Vec<f64> = (0..n_ff_exp)
                .map(|j| {
                    let gv = dot(&gate[gs + j * ne..gs + (j + 1) * ne], &xr);
                    let uv = dot(&up[gs + j * ne..gs + (j + 1) * ne], &xr);
                    swiglu_clamp_ref(gv, uv, swiglu_clamp)
                })
                .collect();
            let w_e = probs[e] / wsum * scale;
            for i in 0..ne {
                out[row * ne + i] += w_e
                    * down[ds + i * n_ff_exp..ds + (i + 1) * n_ff_exp]
                        .iter()
                        .zip(&actv)
                        .map(|(a, b)| *a as f64 * b)
                        .sum::<f64>();
            }
        }
    }
    out
}

/// Two tokens whose `ffn_gate_tid2eid` rows name DIFFERENT experts, plus a per-layer SwiGLU clamp
/// on the routed experts. Pins, red-then-green (deviations injected into the CPU arm — see the
/// commit message):
/// * the ids drive the selection (falling back to top-k routes both rows the same and goes red);
/// * the routing WEIGHTS are the router's own `sqrt(softplus)` probs at the hash ids, renormalized
///   — the other plausible reading, uniform `1/n_used`, is asserted to differ and to fail;
/// * the routed-expert clamp is the same pre-SiLU / one-sided-gate arithmetic as the dense path.
///
/// `ne`/`n_ff_exp` = 32: the Vulkan expert id-GEMV decodes 32-element sub-blocks, so anything
/// smaller would cross-check against a silent all-zero GPU output.
#[test]
fn moe_hash_routing_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used, n_ff_exp) = (32usize, 6usize, 2usize, 32usize);
    let rows = 2usize;
    // Row 0 → experts {4, 1}; row 1 → experts {0, 5}. Disjoint, and NEITHER is the top-2 the
    // router would pick (the router's lead terms below rank 0 > 1 > 2 > 3 > 5 > 4 for both rows).
    let ids: [usize; 4] = [4, 1, 0, 5];
    // The handle is I32; `run` uploads an f32 slice verbatim, so carry the i32 BYTES through the
    // f32 wire type. Backends widen them back to plain integers (`bytes_to_f32`'s I32 arm).
    let idwire: Vec<f32> = ids.iter().map(|&e| f32::from_bits(e as u32)).collect();
    let limit = 0.5f32;

    let build = |hash: bool, clamp: Option<infr_core::graph::SwigluClamp>| {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * ne));
        let router_x = g.input(f32d(rows * ne));
        let eids = g.input(TensorDesc::new(vec![rows, n_used], DType::I32));
        let router = g.weight(f32d(n_expert * ne));
        let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
        let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
        let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
        let dst = g.output(f32d(rows * ne));
        g.push(Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: n_ff_exp as u32,
            scale: 1.0,
            act: Activation::Silu,
            swiglu_clamp: clamp,
            gating: MoeGating::SqrtSoftplus,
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
            expert_ids: hash.then_some(eids),
        });
        (
            g, x, router_x, eids, router, gate_exps, up_exps, down_exps, dst,
        )
    };

    // Router rows = lead[e] * [1, 0, …]; `x` rows differ in their first element, so the two tokens
    // get different logits (and different weights) while the top-2 ranking stays 0, 1 for both.
    let lead = [3.0f32, 2.0, 1.5, 1.0, -1.0, 0.5];
    let mut xi = synth(rows * ne, 21);
    xi[0] = 1.0;
    xi[ne] = 0.6;
    let ri: Vec<f32> = (0..n_expert * ne)
        .map(|i| if i % ne == 0 { lead[i / ne] } else { 0.0 })
        .collect();
    // Scaled up so the gate/up projections land well outside ±limit and the clamp actually bites.
    let gi: Vec<f32> = synth(n_expert * n_ff_exp * ne, 12)
        .iter()
        .map(|v| v * 4.0)
        .collect();
    let ui: Vec<f32> = synth(n_expert * n_ff_exp * ne, 13)
        .iter()
        .map(|v| v * 4.0)
        .collect();
    let di = synth(n_expert * ne * n_ff_exp, 14);

    let go =
        |be: &dyn Backend, hash: bool, clamp: Option<infr_core::graph::SwigluClamp>| -> Vec<f32> {
            let (g, x, rx, eids, router, ge, ue, de, dst) = build(hash, clamp);
            run(
                be,
                &g,
                &[(x, &xi[..]), (rx, &xi[..]), (eids, &idwire[..])],
                &[
                    (router, &ri[..]),
                    (ge, &gi[..]),
                    (ue, &ui[..]),
                    (de, &di[..]),
                ],
                dst,
                rows * ne,
            )
        };
    let reference = |hash: bool, clamp: Option<infr_core::graph::SwigluClamp>| -> Vec<f64> {
        moe_v4_ref(
            &xi,
            &ri,
            &gi,
            &ui,
            &di,
            ne,
            n_expert,
            n_used,
            n_ff_exp,
            1.0,
            hash.then_some(&ids[..]),
            clamp.map(|c| c.limit() as f64),
        )
    };

    for clamp in [None, infr_core::graph::swiglu_clamp(limit)] {
        let want = reference(true, clamp);
        let c = go(&cpu, true, clamp);
        let e = maxerr64(&c, &want);
        println!("MoeFfn(hash, clamp={clamp:?}) cpu-vs-ref max_err={e:e}");
        assert!(
            e < 1e-4,
            "hash-routed MoeFfn diverges (clamp={clamp:?}): {e:e}"
        );
        if let Some(vk) = gpu() {
            let v = go(&vk, true, clamp);
            let e = maxerr(&c, &v);
            println!("MoeFfn(hash, clamp={clamp:?}) cpu-vs-vulkan max_err={e:e}");
            assert!(e < 1e-3, "hash-routed MoeFfn diverges on Vulkan: {e:e}");
        }
    }

    // The ids must actually SELECT: top-k routing over the same inputs picks experts {0, 1} for
    // both rows, so ignoring them is a visibly different output rather than a no-op.
    let hashed = go(&cpu, true, None);
    let topk = go(&cpu, false, None);
    let sep = maxerr(&hashed, &topk);
    println!("hash-vs-topk separation: {sep:e}");
    assert!(
        sep > 1e-2,
        "hash ids and top-k route to the same experts here — the test cannot fail"
    );
    // And the two ROWS must route differently from each other: rows 0/1 share `x` up to their
    // first element, so with a single shared selection their outputs would be near-identical.
    let cross = maxerr(&hashed[..ne], &hashed[ne..]);
    println!("row0-vs-row1 separation: {cross:e}");
    assert!(
        cross > 1e-2,
        "the two tokens' hash rows did not route differently"
    );

    // The WEIGHTS are the router's probs at the hash ids, not uniform. Assert the other plausible
    // reading is measurably different and does NOT match the backend.
    let uniform: Vec<f64> = {
        let mut r = vec![0f64; rows * ne];
        for row in 0..rows {
            let xr: Vec<f64> = xi[row * ne..(row + 1) * ne]
                .iter()
                .map(|&v| v as f64)
                .collect();
            for k in 0..n_used {
                let e = ids[row * n_used + k];
                let (gs, ds) = (e * n_ff_exp * ne, e * ne * n_ff_exp);
                let actv: Vec<f64> = (0..n_ff_exp)
                    .map(|j| {
                        let gv: f64 = gi[gs + j * ne..gs + (j + 1) * ne]
                            .iter()
                            .zip(&xr)
                            .map(|(a, b)| *a as f64 * b)
                            .sum();
                        let uv: f64 = ui[gs + j * ne..gs + (j + 1) * ne]
                            .iter()
                            .zip(&xr)
                            .map(|(a, b)| *a as f64 * b)
                            .sum();
                        swiglu_clamp_ref(gv, uv, None)
                    })
                    .collect();
                for i in 0..ne {
                    r[row * ne + i] += (1.0 / n_used as f64)
                        * di[ds + i * n_ff_exp..ds + (i + 1) * n_ff_exp]
                            .iter()
                            .zip(&actv)
                            .map(|(a, b)| *a as f64 * b)
                            .sum::<f64>();
                }
            }
        }
        r
    };
    let d_uniform = maxerr64(&hashed, &uniform);
    println!("hash weights: router-probs-vs-uniform separation={d_uniform:e}");
    assert!(
        d_uniform > 1e-2,
        "uniform 1/n_used weights are indistinguishable from the router probs here — the \
         weight-source assertion cannot fail"
    );
}

/// `Op::GatherI32` feeding `Op::MoeFfn::expert_ids` — the two-op chain a DeepSeek V4 hash-routed
/// layer emits, against the same from-definition f64 reference [`moe_hash_routing_parity`] uses.
///
/// The reference is fed ids gathered ON THE HOST out of the same table bytes, so the assertion
/// pins the GATHERED IDS themselves, not merely that something ran: one wrong id runs a different
/// expert, and the separation that buys is measured and printed below (`right-row-vs-row-0`)
/// rather than assumed. Both backends are held to the same reference, so CPU and Vulkan are
/// cross-checked on the ids as well as on the MoE arithmetic.
#[test]
fn gather_i32_hash_selection_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used, n_ff_exp) = (32usize, 6usize, 2usize, 32usize);
    let (rows, vocab) = (2usize, 8usize);
    // The two tokens this "prompt" feeds. Neither is row 0, so a gather that ignored `ids` and read
    // the first row would be caught, and they differ from each other, so one that read a single
    // shared row would be too.
    let toks: [i32; 2] = [5, 2];
    // `[n_used, vocab]` table: token t names experts {(3t) % 6, (5t + 1) % 6}. Every row is
    // distinct, so gathering the wrong ROW is a different selection.
    let table: Vec<i32> = (0..vocab)
        .flat_map(|t| [((3 * t) % n_expert) as i32, ((5 * t + 1) % n_expert) as i32])
        .collect();
    // The i32 handles ride the f32 wire type `run` uploads (see `moe_hash_routing_parity`).
    let wire = |v: &[i32]| -> Vec<f32> { v.iter().map(|&e| f32::from_bits(e as u32)).collect() };
    let (tokwire, tabwire) = (wire(&toks), wire(&table));
    // What the gather must produce: row r = the table row of token `toks[r]`.
    let want_ids: Vec<usize> = toks
        .iter()
        .flat_map(|&t| {
            let b = t as usize * n_used;
            table[b..b + n_used].iter().map(|&e| e as usize)
        })
        .collect();
    println!("gather_i32 expects ids {want_ids:?} for tokens {toks:?}");

    let build = || {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * ne));
        let ids = g.input(TensorDesc::new(vec![rows], DType::I32));
        let tbl = g.weight(TensorDesc::new(vec![n_used, vocab], DType::I32));
        let sel = g.internal(TensorDesc::new(vec![rows, n_used], DType::I32));
        let router = g.weight(f32d(n_expert * ne));
        let gate_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
        let up_exps = g.weight(f32d(n_expert * n_ff_exp * ne));
        let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
        let dst = g.output(f32d(rows * ne));
        g.push(Op::GatherI32 {
            ids,
            table: tbl,
            dst: sel,
            rows: rows as u32,
            ne: n_used as u32,
        });
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: n_ff_exp as u32,
            scale: 1.0,
            act: Activation::Silu,
            swiglu_clamp: None,
            gating: MoeGating::SqrtSoftplus,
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
            expert_ids: Some(sel),
        });
        (g, x, ids, tbl, router, gate_exps, up_exps, down_exps, dst)
    };

    let mut xi = synth(rows * ne, 21);
    xi[0] = 1.0;
    xi[ne] = 0.6;
    let ri = synth(n_expert * ne, 5);
    let gi = synth(n_expert * n_ff_exp * ne, 12);
    let ui = synth(n_expert * n_ff_exp * ne, 13);
    let di = synth(n_expert * ne * n_ff_exp, 14);

    let go = |be: &dyn Backend| -> Vec<f32> {
        let (g, x, ids, tbl, router, ge, ue, de, dst) = build();
        run(
            be,
            &g,
            &[(x, &xi[..]), (ids, &tokwire[..])],
            &[
                (tbl, &tabwire[..]),
                (router, &ri[..]),
                (ge, &gi[..]),
                (ue, &ui[..]),
                (de, &di[..]),
            ],
            dst,
            rows * ne,
        )
    };
    let reference = |ids: &[usize]| -> Vec<f64> {
        moe_v4_ref(
            &xi,
            &ri,
            &gi,
            &ui,
            &di,
            ne,
            n_expert,
            n_used,
            n_ff_exp,
            1.0,
            Some(ids),
            None,
        )
    };

    let want = reference(&want_ids);
    let c = go(&cpu);
    let e = maxerr64(&c, &want);
    println!("GatherI32+MoeFfn cpu-vs-ref max_err={e:e}");
    assert!(e < 1e-4, "the CPU gather selected different experts: {e:e}");

    // The separation that makes the assertion above meaningful: reading the WRONG table row (token
    // 0's, for both output rows) is a different answer by a whole signal, not a rounding.
    let wrong: Vec<usize> = (0..rows)
        .flat_map(|_| table[..n_used].iter().map(|&e| e as usize))
        .collect();
    let sep = maxerr64(&c, &reference(&wrong));
    println!("GatherI32 right-row-vs-row-0 separation={sep:e} (wrong ids {wrong:?})");
    assert!(
        sep > 1e-2,
        "gathering row 0 instead of the token's row is indistinguishable here — the test cannot \
         fail"
    );

    if let Some(vk) = gpu() {
        let v = go(&vk);
        let e = maxerr64(&v, &want);
        println!("GatherI32+MoeFfn vulkan-vs-ref max_err={e:e}");
        assert!(
            e < 1e-3,
            "the Vulkan gather selected different experts: {e:e}"
        );
        let cv = maxerr(&c, &v);
        println!("GatherI32+MoeFfn cpu-vs-vulkan max_err={cv:e}");
        assert!(
            cv < 1e-3,
            "GatherI32 diverges between CPU and Vulkan: {cv:e}"
        );
    }
}

/// `Op::MoeFfn` with [`infr_core::graph::SwigluClamp::PostAct`] across all Vulkan MoE routes:
/// small-M (split and fused), batched `-DQ8` (split and fused), and paged (batched + small-M).
#[test]
fn moe_post_act_clamp_parity() {
    let cpu = infr_cpu::CpuBackend::new();
    let clamp = infr_core::graph::swiglu_clamp_post(0.8);
    let pre_clamp = infr_core::graph::swiglu_clamp(0.8);

    // 1. Small-M (F32, rows = 2, split & fused gate/up, Sigmoid + exp_probs_b).
    {
        let (ne, n_expert, n_used, n_ff_exp, rows) = (32usize, 6usize, 2usize, 32usize, 2usize);
        let mut xi = synth(rows * ne, 31);
        for v in &mut xi {
            *v *= 2.0;
        }
        let ri = synth(n_expert * ne, 32);
        let bi = [0.1f32, -0.2, 0.3, -0.1, 0.25, -0.15];
        let gi: Vec<f32> = synth(n_expert * n_ff_exp * ne, 33)
            .into_iter()
            .map(|v| v * 4.0)
            .collect();
        let ui: Vec<f32> = synth(n_expert * n_ff_exp * ne, 34)
            .into_iter()
            .map(|v| v * 4.0)
            .collect();
        let di = synth(n_expert * ne * n_ff_exp, 35);
        let mut gu = Vec::with_capacity(n_expert * 2 * n_ff_exp * ne);
        for e in 0..n_expert {
            gu.extend_from_slice(&gi[e * n_ff_exp * ne..(e + 1) * n_ff_exp * ne]);
            gu.extend_from_slice(&ui[e * n_ff_exp * ne..(e + 1) * n_ff_exp * ne]);
        }

        let run_small = |be: &dyn Backend,
                         fused: bool,
                         cl: Option<infr_core::graph::SwigluClamp>| {
            let mut g = Graph::new();
            let x = g.input(f32d(rows * ne));
            let router = g.weight(f32d(n_expert * ne));
            let gate_exps = g.weight(f32d(n_expert * (if fused { 2 } else { 1 }) * n_ff_exp * ne));
            let up_exps = if fused {
                gate_exps
            } else {
                g.weight(f32d(n_expert * n_ff_exp * ne))
            };
            let down_exps = g.weight(f32d(n_expert * ne * n_ff_exp));
            let epb = g.weight(f32d(n_expert));
            let dst = g.output(f32d(rows * ne));
            g.push(Op::MoeFfn {
                x,
                router_x: x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                in_scale: None,
                down_scale: None,
                fused_gate_up: fused,
                ungated: false,
                router_ne: 0,
                dst,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: n_ff_exp as u32,
                scale: 0.75,
                act: Activation::Silu,
                gating: MoeGating::Sigmoid,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: Some(epb),
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                swiglu_clamp: cl,
                expert_ids: None,
            });
            let mut ws = vec![
                (router, &ri[..]),
                (gate_exps, if fused { &gu[..] } else { &gi[..] }),
                (down_exps, &di[..]),
                (epb, &bi[..]),
            ];
            if !fused {
                ws.push((up_exps, &ui[..]));
            }
            run(be, &g, &[(x, &xi[..])], &ws, dst, rows * ne)
        };

        let c_post = run_small(&cpu, false, clamp);
        let c_pre = run_small(&cpu, false, pre_clamp);
        assert!(
            maxerr(&c_post, &c_pre) > 1e-2,
            "PostAct vs PreAct separation too small in small-m MoE"
        );
        if let Some(vk) = gpu() {
            for fused in [false, true] {
                let v = run_small(&vk, fused, clamp);
                let e = maxerr(&c_post, &v);
                println!("MoeFfn(small_m, fused={fused}, PostAct) cpu-vs-vulkan max_err={e:e}");
                assert!(
                    e < 1e-3,
                    "MoeFfn(small_m, fused={fused}, PostAct) diverges on Vulkan: {e:e}"
                );
            }
        }
    }

    #[cfg(not(target_os = "macos"))]
    check_moe_post_act_clamp_batched_vulkan(&cpu);
}

#[cfg(not(target_os = "macos"))]
fn check_moe_post_act_clamp_batched_vulkan(cpu: &infr_cpu::CpuBackend) {
    // 2. Batched + -DQ8 + Paged (Q8_0 weights, ne=64, nff=64, rows=16).
    if let Some(vk) = gpu() {
        let (ne, n_expert, n_used, nff, rows) = (64usize, 4usize, 2usize, 64usize, 16usize);
        let q8_bank = |n_rows: usize, seed: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n_rows * (ne / 32) * 34);
            for r in 0..n_rows {
                let d = half::f16::from_f32(0.012 + 0.001 * ((r + seed) % 7) as f32);
                for k in 0..ne {
                    if k % 32 == 0 {
                        out.extend_from_slice(&d.to_le_bytes());
                    }
                    let q = (((r * 5 + k * 7 + seed * 3) % 29) as i8) - 14;
                    out.push(q as u8);
                }
            }
            out
        };
        let rq = q8_bank(n_expert, 1);
        let gq = q8_bank(n_expert * nff, 2);
        let uq = q8_bank(n_expert * nff, 3);
        let dq = q8_bank(n_expert * ne, 4);
        let mut guq = Vec::with_capacity(gq.len() + uq.len());
        let g_exp_bytes = nff * (ne / 32) * 34;
        let u_exp_bytes = nff * (ne / 32) * 34;
        for e in 0..n_expert {
            guq.extend_from_slice(&gq[e * g_exp_bytes..(e + 1) * g_exp_bytes]);
            guq.extend_from_slice(&uq[e * u_exp_bytes..(e + 1) * u_exp_bytes]);
        }
        let xi: Vec<f32> = (0..rows * ne)
            .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.2)
            .collect();
        let q8_post = infr_core::graph::swiglu_clamp_post(0.35);
        let q8_pre = infr_core::graph::swiglu_clamp(0.35);

        let mk_graph = |fused: bool, cl: Option<infr_core::graph::SwigluClamp>| {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
            let router = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let gate_exps = g.weight(TensorDesc::new(
                vec![n_expert, if fused { 2 * nff } else { nff }, ne],
                DType::Q8_0,
            ));
            let up_exps = if fused {
                gate_exps
            } else {
                g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0))
            };
            let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
            let dst = g.output(TensorDesc::new(vec![rows, ne], DType::F32));
            g.push(Op::MoeFfn {
                x,
                router_x: x,
                router,
                gate_exps,
                up_exps,
                down_exps,
                in_scale: None,
                down_scale: None,
                fused_gate_up: fused,
                ungated: false,
                router_ne: 0,
                dst,
                ne: ne as u32,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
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
                swiglu_clamp: cl,
                expert_ids: None,
            });
            (g, x, router, gate_exps, up_exps, down_exps, dst)
        };

        let run_q8_res = |be: &dyn Backend,
                          fused: bool,
                          cl: Option<infr_core::graph::SwigluClamp>|
         -> Vec<f32> {
            let (g, x, r, ge, ue, de, dst) = mk_graph(fused, cl);
            let plan = be.compile(&g).expect("compile");
            let mk = |bytes: &[u8], usage| {
                let b = be.alloc(bytes.len(), usage).unwrap();
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = mk(bytemuck::cast_slice(&xi), BufferUsage::Activations);
            let rb = mk(&rq, BufferUsage::Weights);
            let gb = mk(if fused { &guq } else { &gq }, BufferUsage::Weights);
            let ub = (!fused).then(|| mk(&uq, BufferUsage::Weights));
            let db = mk(&dq, BufferUsage::Weights);
            let yb = be.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref());
            bind.bind(r, rb.as_ref());
            bind.bind(ge, gb.as_ref());
            if let Some(ub) = &ub {
                bind.bind(ue, ub.as_ref());
            }
            bind.bind(de, db.as_ref());
            bind.bind(dst, yb.as_ref());
            be.execute(plan.as_ref(), &bind).expect("execute");
            let mut out = vec![0f32; rows * ne];
            be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };

        let c_pre = run_q8_res(cpu, false, q8_pre);
        for fused in [false, true] {
            let c = run_q8_res(cpu, fused, q8_post);
            assert!(
                maxerr(&c, &c_pre) > 1e-2,
                "PostAct vs PreAct separation too small in batched Q8_0 MoE"
            );
            let v = run_q8_res(&vk, fused, q8_post);
            let e = maxerr(&c, &v);
            println!("MoeFfn(batched, fused={fused}, Q8_0, PostAct) cpu-vs-vulkan max_err={e:e}");
            assert!(
                e < 2e-2,
                "MoeFfn(batched, fused={fused}, PostAct) diverges on Vulkan: {e:e}"
            );
            if vk.capabilities().i8_dot {
                let built = vk.built_kernel_names();
                let want = if fused {
                    "silu_mul_fused_q8_post_clamp"
                } else {
                    "silu_mul_q8_post_clamp"
                };
                assert!(
                    built.contains(&want),
                    "expected batched PostAct to build {want}: {built:?}"
                );
            }
        }

        // Paged MoE with PostAct on a fresh VulkanBackend.
        if let Some(vk_paged) = gpu() {
            use infr_vulkan::pager::{
                ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
            };
            use std::sync::Arc;

            let (g, x, r, ge, ue, de, dst) = mk_graph(false, q8_post);
            let plan = vk_paged.compile(&g).expect("compile paged");
            let spec = |role: Role, bytes: usize| MoePoolSpec {
                role,
                slot_bytes: bytes / n_expert,
                n_slots: n_expert,
                host: None,
            };
            vk_paged
                .init_moe_pager(MoePagerLayout {
                    n_blocks: n_expert,
                    pools: vec![
                        spec(Role::Gate, gq.len()),
                        spec(Role::Up, uq.len()),
                        spec(Role::Down, dq.len()),
                    ],
                    ring_bytes: 0,
                })
                .expect("init moe pager");
            let mut phs = Vec::new();
            for (role, tid, bank) in [
                (Role::Gate, ge, &gq),
                (Role::Up, ue, &uq),
                (Role::Down, de, &dq),
            ] {
                let ph = vk_paged.alloc(4, BufferUsage::Weights).unwrap();
                vk_paged
                    .register_paged_expert(
                        role,
                        buffer_identity(ph.as_ref()),
                        ExpertSource {
                            bytes: ExpertBytes::Mmap(Arc::new(bank.clone())),
                            stride_bytes: bank.len() / n_expert,
                            layer_base: 0,
                        },
                        n_expert,
                    )
                    .expect("register paged expert");
                phs.push((tid, ph));
            }
            let xb = vk_paged
                .alloc(xi.len() * 4, BufferUsage::Activations)
                .unwrap();
            vk_paged
                .upload(xb.as_ref(), bytemuck::cast_slice(&xi))
                .unwrap();
            let rb = vk_paged.alloc(rq.len(), BufferUsage::Weights).unwrap();
            vk_paged.upload(rb.as_ref(), &rq).unwrap();
            let yb = vk_paged
                .alloc(rows * ne * 4, BufferUsage::Readback)
                .unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref());
            bind.bind(r, rb.as_ref());
            for (tid, ph) in &phs {
                bind.bind(*tid, ph.as_ref());
            }
            bind.bind(dst, yb.as_ref());
            vk_paged
                .execute(plan.as_ref(), &bind)
                .expect("execute paged");
            let mut v_paged = vec![0f32; rows * ne];
            vk_paged
                .download(yb.as_ref(), bytemuck::cast_slice_mut(&mut v_paged))
                .unwrap();
            let c = run_q8_res(cpu, false, q8_post);
            let e = maxerr(&c, &v_paged);
            println!("MoeFfn(paged, Q8_0, PostAct) cpu-vs-vulkan max_err={e:e}");
            assert!(e < 2e-2, "MoeFfn(paged, PostAct) diverges on Vulkan: {e:e}");
        }
    }
}

/// Paged `Op::MoeFfn` with hash routing (`expert_ids`) and `SwigluClamp::PreAct` on both small-M
/// (`rows = 1`) and batched (`rows = 16`, `-DQ8`) routes against CPU.
#[cfg(not(target_os = "macos"))]
#[test]
fn paged_moe_hash_routing_and_preact_clamp_parity() {
    use infr_core::graph::{Activation, MoeGating, SwigluClamp};
    use infr_vulkan::pager::{
        ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
    };
    use std::sync::Arc;

    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used, nff) = (64usize, 6usize, 2usize, 64usize);
    let clamp = Some(SwigluClamp::PreAct(0.5));

    let q8_bank = |n_rows: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(n_rows * (ne / 32) * 34);
        for r in 0..n_rows {
            let d = half::f16::from_f32(0.015 + 0.002 * ((r + seed) % 7) as f32);
            for k in 0..ne {
                if k % 32 == 0 {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                let q = (((r * 5 + k * 7 + seed * 3) % 29) as i8) - 14;
                out.push(q as u8);
            }
        }
        out
    };
    let rq = q8_bank(n_expert, 1);
    let gq = q8_bank(n_expert * nff, 2);
    let uq = q8_bank(n_expert * nff, 3);
    let dq = q8_bank(n_expert * ne, 4);

    for rows in [1usize, 16usize] {
        let xi: Vec<f32> = (0..rows * ne)
            .map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) / 2.0)
            .collect();
        // Deterministic hash-routed expert ids (distinct per row, different from router argmax).
        let eids: Vec<i32> = (0..rows)
            .flat_map(|r| {
                let a = ((r * 2 + 1) % n_expert) as i32;
                let b = ((r * 2 + 4) % n_expert) as i32;
                [a, b]
            })
            .collect();

        let mk_graph = |swiglu_clamp: Option<SwigluClamp>| {
            let mut g = Graph::new();
            let x = g.input(f32d(rows * ne));
            let r = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
            let ge = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
            let ue = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
            let de = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
            let eid = g.input(TensorDesc::new(vec![rows, n_used], DType::I32));
            let dst = g.output(f32d(rows * ne));
            g.push(Op::MoeFfn {
                x,
                router_x: x,
                router: r,
                gate_exps: ge,
                up_exps: ue,
                down_exps: de,
                dst,
                ne: ne as u32,
                router_ne: 0,
                n_expert: n_expert as u32,
                n_used: n_used as u32,
                n_ff_exp: nff as u32,
                scale: 1.0,
                act: Activation::Silu,
                gating: MoeGating::SqrtSoftplus,
                norm_w: true,
                weight_before: false,
                ep_band: None,
                exp_probs_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                fused_gate_up: false,
                in_scale: None,
                down_scale: None,
                swiglu_clamp,
                expert_ids: Some(eid),
                router_b: None,
                gate_exps_b: None,
                up_exps_b: None,
                down_exps_b: None,
                ungated: false,
            });
            (g, x, r, ge, ue, de, eid, dst)
        };

        let run_cpu = |swiglu_clamp: Option<SwigluClamp>| {
            let (g, x, r, ge, ue, de, eid, dst) = mk_graph(swiglu_clamp);
            let binds = [
                (
                    x,
                    bytemuck::cast_slice(&xi).to_vec(),
                    BufferUsage::Activations,
                ),
                (r, rq.clone(), BufferUsage::Weights),
                (ge, gq.clone(), BufferUsage::Weights),
                (ue, uq.clone(), BufferUsage::Weights),
                (de, dq.clone(), BufferUsage::Weights),
                (
                    eid,
                    bytemuck::cast_slice(&eids).to_vec(),
                    BufferUsage::Activations,
                ),
            ];
            exec_bytes(&cpu, &g, &binds, dst, rows * ne)
        };

        let c_clamped = run_cpu(clamp);
        let c_unclamped = run_cpu(None);
        assert!(
            maxerr(&c_clamped, &c_unclamped) > 1e-2,
            "PreAct clamp did not bite at rows={rows} — fixture needs larger activations"
        );

        if let Some(vk_paged) = gpu() {
            let (g, x, r, ge, ue, de, eid, dst) = mk_graph(clamp);
            let plan = vk_paged.compile(&g).expect("compile paged hash MoeFfn");
            let spec = |role: Role, bytes: usize| MoePoolSpec {
                role,
                slot_bytes: bytes / n_expert,
                n_slots: n_expert,
                host: None,
            };
            vk_paged
                .init_moe_pager(MoePagerLayout {
                    n_blocks: n_expert,
                    pools: vec![
                        spec(Role::Gate, gq.len()),
                        spec(Role::Up, uq.len()),
                        spec(Role::Down, dq.len()),
                    ],
                    ring_bytes: 0,
                })
                .expect("init moe pager");
            let mut phs = Vec::new();
            for (role, tid, bank) in [
                (Role::Gate, ge, &gq),
                (Role::Up, ue, &uq),
                (Role::Down, de, &dq),
            ] {
                let ph = vk_paged.alloc(4, BufferUsage::Weights).unwrap();
                vk_paged
                    .register_paged_expert(
                        role,
                        buffer_identity(ph.as_ref()),
                        ExpertSource {
                            bytes: ExpertBytes::Mmap(Arc::new(bank.clone())),
                            stride_bytes: bank.len() / n_expert,
                            layer_base: 0,
                        },
                        n_expert,
                    )
                    .expect("register paged expert");
                phs.push((tid, ph));
            }
            let xb = vk_paged
                .alloc(xi.len() * 4, BufferUsage::Activations)
                .unwrap();
            vk_paged
                .upload(xb.as_ref(), bytemuck::cast_slice(&xi))
                .unwrap();
            let rb = vk_paged.alloc(rq.len(), BufferUsage::Weights).unwrap();
            vk_paged.upload(rb.as_ref(), &rq).unwrap();
            let eb = vk_paged
                .alloc(eids.len() * 4, BufferUsage::Activations)
                .unwrap();
            vk_paged
                .upload(eb.as_ref(), bytemuck::cast_slice(&eids))
                .unwrap();
            let yb = vk_paged
                .alloc(rows * ne * 4, BufferUsage::Readback)
                .unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref());
            bind.bind(r, rb.as_ref());
            for (tid, ph) in &phs {
                bind.bind(*tid, ph.as_ref());
            }
            bind.bind(eid, eb.as_ref());
            bind.bind(dst, yb.as_ref());
            vk_paged
                .execute(plan.as_ref(), &bind)
                .expect("execute paged hash MoeFfn");
            let mut v_paged = vec![0f32; rows * ne];
            vk_paged
                .download(yb.as_ref(), bytemuck::cast_slice_mut(&mut v_paged))
                .unwrap();
            let e = maxerr(&c_clamped, &v_paged);
            println!("MoeFfn(paged, rows={rows}, Q8_0, hash+PreAct) cpu-vs-vulkan max_err={e:e}");
            assert!(
                e < 2e-2,
                "MoeFfn(paged, rows={rows}, hash+PreAct) diverges on Vulkan: {e:e}"
            );
        }
    }
}

/// Ungated ReLU² LatentMoE (`ungated: true`, `router_ne != ne`, `act: Activation::ReluSquared`,
/// sigmoid gating + `exp_probs_b` + `norm_w` + `scale`) across small-M (`rows = 1, 4`), batched
/// (`rows = 16`, Q8_0 with fused `relu_squared_q8`), and paged Vulkan routes against CPU.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_ungated_latent_relu2_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, router_ne, n_expert, n_used, nff) = (64usize, 128usize, 6usize, 2usize, 64usize);

    let r_f32: Vec<f32> = synth(n_expert * router_ne, 501)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let u_f32: Vec<f32> = synth(n_expert * nff * ne, 502)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let d_f32: Vec<f32> = synth(n_expert * ne * nff, 503)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let epb: Vec<f32> = (0..n_expert).map(|e| (e as f32 - 2.5) * 0.4).collect();
    let encode_q8_0 = |src: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 34);
        for blk in src.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &x in blk {
                out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    };
    let rq = encode_q8_0(&r_f32);
    let uq = encode_q8_0(&u_f32);
    let dq = encode_q8_0(&d_f32);

    let mk_graph = |rows: usize| {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * ne));
        let router_x = g.input(f32d(rows * router_ne));
        let router = g.weight(TensorDesc::new(vec![n_expert, router_ne], DType::Q8_0));
        let up_exps = g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0));
        let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, nff], DType::Q8_0));
        let exp_probs_b = g.weight(f32d(n_expert));
        let dst = g.output(f32d(rows * ne));
        g.push(Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps: up_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: true,
            router_ne: router_ne as u32,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.75,
            act: Activation::ReluSquared,
            gating: MoeGating::Sigmoid,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: Some(exp_probs_b),
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        (g, x, router_x, router, up_exps, down_exps, exp_probs_b, dst)
    };

    for rows in [1usize, 4, 16] {
        let xi: Vec<f32> = synth(rows * ne, 510 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let rxi: Vec<f32> = synth(rows * router_ne, 520 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let (g, x, router_x, router, up_exps, down_exps, exp_probs_b, dst) = mk_graph(rows);
        let run_be = |be: &dyn Backend| {
            let plan = be.compile(&g).expect("compile");
            let alloc_up = |usage: BufferUsage, bytes: &[u8]| {
                let b = be.alloc(bytes.len(), usage).unwrap();
                be.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = alloc_up(BufferUsage::Activations, bytemuck::cast_slice(&xi));
            let rxb = alloc_up(BufferUsage::Activations, bytemuck::cast_slice(&rxi));
            let rb = alloc_up(BufferUsage::Weights, &rq);
            let ub = alloc_up(BufferUsage::Weights, &uq);
            let db = alloc_up(BufferUsage::Weights, &dq);
            let eb = alloc_up(BufferUsage::Weights, bytemuck::cast_slice(&epb));
            let yb = be.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref())
                .bind(router_x, rxb.as_ref())
                .bind(router, rb.as_ref())
                .bind(up_exps, ub.as_ref())
                .bind(down_exps, db.as_ref())
                .bind(exp_probs_b, eb.as_ref())
                .bind(dst, yb.as_ref());
            be.execute(plan.as_ref(), &bind).expect("execute");
            let mut out = vec![0f32; rows * ne];
            be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let c = run_be(&cpu);
        let v = run_be(&vk);
        let err = maxerr(&c, &v);
        println!("MoeFfn(ungated, latent, ReluSquared, rows={rows}) max_err={err:e}");
        assert!(
            err < 2e-2,
            "MoeFfn(ungated, latent, ReluSquared, rows={rows}) diverges: {err:e}"
        );
        if rows == 16 && vk.capabilities().i8_dot {
            let built = vk.built_kernel_names();
            assert!(
                built.contains(&"relu_squared_q8"),
                "expected batched ungated ReluSquared MoE to fuse relu_squared_q8: {built:?}"
            );
        }
    }

    // Paged ungated LatentMoE (batched rows = 16) on a fresh VulkanBackend.
    if let Some(vk_paged) = gpu() {
        use infr_vulkan::pager::{
            ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
        };
        use std::sync::Arc;

        let rows = 16usize;
        let xi: Vec<f32> = synth(rows * ne, 510 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let rxi: Vec<f32> = synth(rows * router_ne, 520 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let (g, x, router_x, router, up_exps, down_exps, exp_probs_b, dst) = mk_graph(rows);
        let plan = vk_paged.compile(&g).expect("compile paged");
        let spec = |role: Role, bytes: usize| MoePoolSpec {
            role,
            slot_bytes: bytes / n_expert,
            n_slots: n_expert,
            host: None,
        };
        vk_paged
            .init_moe_pager(MoePagerLayout {
                n_blocks: n_expert,
                pools: vec![spec(Role::Gate, uq.len()), spec(Role::Down, dq.len())],
                ring_bytes: 0,
            })
            .expect("init moe pager");
        let up_ph = vk_paged.alloc(4, BufferUsage::Weights).unwrap();
        vk_paged
            .register_paged_expert(
                Role::Gate,
                buffer_identity(up_ph.as_ref()),
                ExpertSource {
                    bytes: ExpertBytes::Mmap(Arc::new(uq.clone())),
                    stride_bytes: uq.len() / n_expert,
                    layer_base: 0,
                },
                n_expert,
            )
            .expect("register paged up/gate");
        let dn_ph = vk_paged.alloc(4, BufferUsage::Weights).unwrap();
        vk_paged
            .register_paged_expert(
                Role::Down,
                buffer_identity(dn_ph.as_ref()),
                ExpertSource {
                    bytes: ExpertBytes::Mmap(Arc::new(dq.clone())),
                    stride_bytes: dq.len() / n_expert,
                    layer_base: 0,
                },
                n_expert,
            )
            .expect("register paged down");
        let xb = vk_paged
            .alloc(xi.len() * 4, BufferUsage::Activations)
            .unwrap();
        vk_paged
            .upload(xb.as_ref(), bytemuck::cast_slice(&xi))
            .unwrap();
        let rxb = vk_paged
            .alloc(rxi.len() * 4, BufferUsage::Activations)
            .unwrap();
        vk_paged
            .upload(rxb.as_ref(), bytemuck::cast_slice(&rxi))
            .unwrap();
        let rb = vk_paged.alloc(rq.len(), BufferUsage::Weights).unwrap();
        vk_paged.upload(rb.as_ref(), &rq).unwrap();
        let eb = vk_paged.alloc(epb.len() * 4, BufferUsage::Weights).unwrap();
        vk_paged
            .upload(eb.as_ref(), bytemuck::cast_slice(&epb))
            .unwrap();
        let yb = vk_paged
            .alloc(rows * ne * 4, BufferUsage::Readback)
            .unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, xb.as_ref())
            .bind(router_x, rxb.as_ref())
            .bind(router, rb.as_ref())
            .bind(up_exps, up_ph.as_ref())
            .bind(down_exps, dn_ph.as_ref())
            .bind(exp_probs_b, eb.as_ref())
            .bind(dst, yb.as_ref());
        vk_paged
            .execute(plan.as_ref(), &bind)
            .expect("execute paged");
        let mut v_paged = vec![0f32; rows * ne];
        vk_paged
            .download(yb.as_ref(), bytemuck::cast_slice_mut(&mut v_paged))
            .unwrap();
        let c = {
            let plan = cpu.compile(&g).unwrap();
            let alloc_up = |usage: BufferUsage, bytes: &[u8]| {
                let b = cpu.alloc(bytes.len(), usage).unwrap();
                cpu.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = alloc_up(BufferUsage::Activations, bytemuck::cast_slice(&xi));
            let rxb = alloc_up(BufferUsage::Activations, bytemuck::cast_slice(&rxi));
            let rb = alloc_up(BufferUsage::Weights, &rq);
            let ub = alloc_up(BufferUsage::Weights, &uq);
            let db = alloc_up(BufferUsage::Weights, &dq);
            let eb = alloc_up(BufferUsage::Weights, bytemuck::cast_slice(&epb));
            let yb = cpu.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref())
                .bind(router_x, rxb.as_ref())
                .bind(router, rb.as_ref())
                .bind(up_exps, ub.as_ref())
                .bind(down_exps, db.as_ref())
                .bind(exp_probs_b, eb.as_ref())
                .bind(dst, yb.as_ref());
            cpu.execute(plan.as_ref(), &bind).unwrap();
            let mut out = vec![0f32; rows * ne];
            cpu.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let err = maxerr(&c, &v_paged);
        println!("MoeFfn(paged, ungated, latent, ReluSquared, rows={rows}) max_err={err:e}");
        assert!(
            err < 2e-2,
            "MoeFfn(paged, ungated, latent, ReluSquared) diverges: {err:e}"
        );
    }
}

/// `Op::MoeFfn` with `Activation::Situ` and LatentMoE (`router_ne != ne`) across small-M,
/// batched (`-DQ8` fused, split and fused gate|up), and paged Vulkan routes against CPU.
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_situ_latent_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, router_ne, n_expert, n_used, n_ff_exp) = (64usize, 128usize, 6usize, 2usize, 64usize);
    let act = Activation::Situ {
        beta: 2.0,
        linear_beta: 1.5,
    };
    let rf: Vec<f32> = synth(n_expert * router_ne, 601)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let gf: Vec<f32> = synth(n_expert * n_ff_exp * ne, 602)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let uf: Vec<f32> = synth(n_expert * n_ff_exp * ne, 603)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let df: Vec<f32> = synth(n_expert * ne * n_ff_exp, 604)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let guf: Vec<f32> = (0..n_expert)
        .flat_map(|e| {
            let off = e * n_ff_exp * ne;
            gf[off..off + n_ff_exp * ne]
                .iter()
                .chain(&uf[off..off + n_ff_exp * ne])
                .copied()
                .collect::<Vec<f32>>()
        })
        .collect();
    let encode_q8_0 = |src: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 34);
        for blk in src.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for &x in blk {
                out.push((x * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    };
    let rq = encode_q8_0(&rf);
    let gq = encode_q8_0(&gf);
    let uq = encode_q8_0(&uf);
    let guq = encode_q8_0(&guf);
    let dq = encode_q8_0(&df);

    let mk_graph = |rows: usize, fused_gate_up: bool| {
        let mut g = Graph::new();
        let x = g.input(f32d(rows * ne));
        let router_x = g.input(f32d(rows * router_ne));
        let router = g.weight(TensorDesc::new(vec![n_expert, router_ne], DType::Q8_0));
        let (gate_exps, up_exps) = if fused_gate_up {
            let gu = g.weight(TensorDesc::new(
                vec![n_expert, 2 * n_ff_exp, ne],
                DType::Q8_0,
            ));
            (gu, gu)
        } else {
            (
                g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], DType::Q8_0)),
                g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], DType::Q8_0)),
            )
        };
        let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, n_ff_exp], DType::Q8_0));
        let dst = g.output(f32d(rows * ne));
        g.push(Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale: None,
            down_scale: None,
            fused_gate_up,
            ungated: false,
            router_ne: router_ne as u32,
            dst,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: n_ff_exp as u32,
            scale: 1.5,
            act,
            swiglu_clamp: None,
            gating: MoeGating::Sigmoid,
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
            expert_ids: None,
        });
        (g, x, router_x, router, gate_exps, up_exps, down_exps, dst)
    };

    for fused_gate_up in [false, true] {
        for rows in [1usize, 4, 16] {
            let xi: Vec<f32> = synth(rows * ne, 610 + rows)
                .into_iter()
                .map(|v| v * 0.25)
                .collect();
            let rxi: Vec<f32> = synth(rows * router_ne, 620 + rows)
                .into_iter()
                .map(|v| v * 0.25)
                .collect();
            let (g, x, router_x, router, gate_exps, up_exps, down_exps, dst) =
                mk_graph(rows, fused_gate_up);
            let exec = |be: &dyn Backend| -> Vec<f32> {
                let plan = be.compile(&g).expect("compile Situ MoeFfn");
                let up_b = |usage: BufferUsage, bytes: &[u8]| {
                    let b = be.alloc(bytes.len(), usage).unwrap();
                    be.upload(b.as_ref(), bytes).unwrap();
                    b
                };
                let xb = up_b(BufferUsage::Activations, bytemuck::cast_slice(&xi));
                let rxb = up_b(BufferUsage::Activations, bytemuck::cast_slice(&rxi));
                let rb = up_b(BufferUsage::Weights, &rq);
                let db = up_b(BufferUsage::Weights, &dq);
                let yb = be.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
                let (gb, ub_opt) = if fused_gate_up {
                    (up_b(BufferUsage::Weights, &guq), None)
                } else {
                    (
                        up_b(BufferUsage::Weights, &gq),
                        Some(up_b(BufferUsage::Weights, &uq)),
                    )
                };
                let mut bind = Bindings::new();
                bind.bind(x, xb.as_ref())
                    .bind(router_x, rxb.as_ref())
                    .bind(router, rb.as_ref())
                    .bind(gate_exps, gb.as_ref())
                    .bind(down_exps, db.as_ref())
                    .bind(dst, yb.as_ref());
                if let Some(ub) = &ub_opt {
                    bind.bind(up_exps, ub.as_ref());
                }
                be.execute(plan.as_ref(), &bind)
                    .expect("execute Situ MoeFfn");
                let mut out = vec![0f32; rows * ne];
                be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
                    .unwrap();
                out
            };
            let c = exec(&cpu);
            let v = exec(&vk);
            let err = maxerr(&c, &v);
            println!("MoeFfn(Situ, latent, fused={fused_gate_up}, rows={rows}) max_err={err:e}");
            assert!(
                err < 2e-2,
                "MoeFfn(Situ, latent, fused={fused_gate_up}, rows={rows}) diverges: {err:e}"
            );
        }
    }

    // Paged MoE route with Activation::Situ (batched rows=16, split gate/up).
    if let Some(vk_paged) = gpu() {
        use infr_vulkan::pager::{
            ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
        };
        use std::sync::Arc;
        let rows = 16usize;
        let xi: Vec<f32> = synth(rows * ne, 630 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let rxi: Vec<f32> = synth(rows * router_ne, 640 + rows)
            .into_iter()
            .map(|v| v * 0.25)
            .collect();
        let (g, x, router_x, router, gate_exps, up_exps, down_exps, dst) = mk_graph(rows, false);
        let plan = vk_paged.compile(&g).expect("compile paged Situ MoeFfn");
        let spec = |role: Role, bytes: usize| MoePoolSpec {
            role,
            slot_bytes: bytes / n_expert,
            n_slots: n_expert,
            host: None,
        };
        vk_paged
            .init_moe_pager(MoePagerLayout {
                n_blocks: n_expert,
                pools: vec![
                    spec(Role::Gate, gq.len()),
                    spec(Role::Up, uq.len()),
                    spec(Role::Down, dq.len()),
                ],
                ring_bytes: 0,
            })
            .expect("init moe pager");
        let reg = |role: Role, data: &Vec<u8>| {
            let ph = vk_paged.alloc(4, BufferUsage::Weights).unwrap();
            vk_paged
                .register_paged_expert(
                    role,
                    buffer_identity(ph.as_ref()),
                    ExpertSource {
                        bytes: ExpertBytes::Mmap(Arc::new(data.clone())),
                        stride_bytes: data.len() / n_expert,
                        layer_base: 0,
                    },
                    n_expert,
                )
                .expect("register paged expert");
            ph
        };
        let gate_ph = reg(Role::Gate, &gq);
        let up_ph = reg(Role::Up, &uq);
        let down_ph = reg(Role::Down, &dq);
        let xb = vk_paged
            .alloc(xi.len() * 4, BufferUsage::Activations)
            .unwrap();
        vk_paged
            .upload(xb.as_ref(), bytemuck::cast_slice(&xi))
            .unwrap();
        let rxb = vk_paged
            .alloc(rxi.len() * 4, BufferUsage::Activations)
            .unwrap();
        vk_paged
            .upload(rxb.as_ref(), bytemuck::cast_slice(&rxi))
            .unwrap();
        let rb = vk_paged.alloc(rq.len(), BufferUsage::Weights).unwrap();
        vk_paged.upload(rb.as_ref(), &rq).unwrap();
        let yb = vk_paged
            .alloc(rows * ne * 4, BufferUsage::Readback)
            .unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, xb.as_ref())
            .bind(router_x, rxb.as_ref())
            .bind(router, rb.as_ref())
            .bind(gate_exps, gate_ph.as_ref())
            .bind(up_exps, up_ph.as_ref())
            .bind(down_exps, down_ph.as_ref())
            .bind(dst, yb.as_ref());
        vk_paged
            .execute(plan.as_ref(), &bind)
            .expect("execute paged Situ MoeFfn");
        let mut v_paged = vec![0f32; rows * ne];
        vk_paged
            .download(yb.as_ref(), bytemuck::cast_slice_mut(&mut v_paged))
            .unwrap();

        let c = {
            let plan = cpu.compile(&g).unwrap();
            let up_b = |usage: BufferUsage, bytes: &[u8]| {
                let b = cpu.alloc(bytes.len(), usage).unwrap();
                cpu.upload(b.as_ref(), bytes).unwrap();
                b
            };
            let xb = up_b(BufferUsage::Activations, bytemuck::cast_slice(&xi));
            let rxb = up_b(BufferUsage::Activations, bytemuck::cast_slice(&rxi));
            let rb = up_b(BufferUsage::Weights, &rq);
            let gb = up_b(BufferUsage::Weights, &gq);
            let ub = up_b(BufferUsage::Weights, &uq);
            let db = up_b(BufferUsage::Weights, &dq);
            let yb = cpu.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
            let mut bind = Bindings::new();
            bind.bind(x, xb.as_ref())
                .bind(router_x, rxb.as_ref())
                .bind(router, rb.as_ref())
                .bind(gate_exps, gb.as_ref())
                .bind(up_exps, ub.as_ref())
                .bind(down_exps, db.as_ref())
                .bind(dst, yb.as_ref());
            cpu.execute(plan.as_ref(), &bind).unwrap();
            let mut out = vec![0f32; rows * ne];
            cpu.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let err = maxerr(&c, &v_paged);
        println!("MoeFfn(paged, Situ, latent, rows={rows}) max_err={err:e}");
        assert!(err < 2e-2, "MoeFfn(paged, Situ, latent) diverges: {err:e}");
    }
}

/// Helper for quantized resident `Op::MoeFfn` Vulkan-vs-CPU parity at arbitrary `rows` and
/// expert `dtype`. Uses `ne = n_ff_exp = 256` (divisible by every quant's superblock size and
/// `BN = 64`), `n_expert = 4`, `n_used = 2`, and `infr_testkit::synth_weight` so every format
/// runs through the real adapter lowering.
#[cfg(not(target_os = "macos"))]
fn moe_quant_resident_parity(vk: &infr_vulkan::VulkanBackend, dt: DType, rows: usize) {
    let cpu = infr_cpu::CpuBackend::new();
    let (ne, n_expert, n_used, n_ff_exp) = (256usize, 4usize, 2usize, 256usize);
    let mut g = Graph::new();
    let x = g.input(f32d(rows * ne));
    let router_x = g.input(f32d(rows * ne));
    let router = g.weight(f32d(n_expert * ne));
    let gate_exps = g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], dt));
    let up_exps = g.weight(TensorDesc::new(vec![n_expert, n_ff_exp, ne], dt));
    let down_exps = g.weight(TensorDesc::new(vec![n_expert, ne, n_ff_exp], dt));
    let dst = g.output(f32d(rows * ne));
    g.push(Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale: None,
        down_scale: None,
        fused_gate_up: false,
        ungated: false,
        router_ne: 0,
        dst,
        ne: ne as u32,
        n_expert: n_expert as u32,
        n_used: n_used as u32,
        n_ff_exp: n_ff_exp as u32,
        scale: 1.0,
        act: Activation::Silu,
        swiglu_clamp: None,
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
        expert_ids: None,
    });

    // Vary router weights across tokens so different experts receive different partial counts.
    let xi: Vec<f32> = synth(rows * ne, 700 + rows + dt as usize)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let ri: Vec<f32> = synth(n_expert * ne, 750 + dt as usize)
        .into_iter()
        .map(|v| v * 0.25)
        .collect();
    let gq = infr_testkit::synth_weight(dt, n_expert * n_ff_exp * ne, 0x1100 + dt as u32);
    let uq = infr_testkit::synth_weight(dt, n_expert * n_ff_exp * ne, 0x2200 + dt as u32);
    let dq = infr_testkit::synth_weight(dt, n_expert * ne * n_ff_exp, 0x3300 + dt as u32);

    let exec = |be: &dyn Backend| -> Vec<f32> {
        let plan = be.compile(&g).expect("compile quant MoeFfn");
        let up_b = |usage: BufferUsage, bytes: &[u8]| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let xb = up_b(BufferUsage::Activations, bytemuck::cast_slice(&xi));
        let rb = up_b(BufferUsage::Weights, bytemuck::cast_slice(&ri));
        let gb = up_b(BufferUsage::Weights, &gq);
        let ub = up_b(BufferUsage::Weights, &uq);
        let db = up_b(BufferUsage::Weights, &dq);
        let yb = be.alloc(rows * ne * 4, BufferUsage::Readback).unwrap();
        let mut bind = Bindings::new();
        bind.bind(x, xb.as_ref())
            .bind(router_x, xb.as_ref())
            .bind(router, rb.as_ref())
            .bind(gate_exps, gb.as_ref())
            .bind(up_exps, ub.as_ref())
            .bind(down_exps, db.as_ref())
            .bind(dst, yb.as_ref());
        be.execute(plan.as_ref(), &bind)
            .expect("execute quant MoeFfn");
        let mut out = vec![0f32; rows * ne];
        be.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut out))
            .unwrap();
        out
    };

    let c = exec(&cpu);
    let v = exec(vk);
    let err = maxerr(&c, &v);
    let scale = c.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let lim = 0.05 * scale + 2e-2;
    println!("MoeFfn({dt:?}, rows={rows}) max_err={err:e} scale={scale:e} lim={lim:e}");
    assert!(
        err.is_finite() && err < lim,
        "MoeFfn({dt:?}, rows={rows}) diverges: max_err={err:e} (lim={lim:e}, scale={scale:e})"
    );
}

/// Small-M (`rows = 4`, within `moe.small_m = 8`) resident `Op::MoeFfn` parity across every
/// format enabled by `small_m_int8_dtype_ok` (`Q4_K`, `Q5_K`, `MXFP4`, `Q6_K`, `Q8_0`, `Q4_0`,
/// `IQ4_NL`).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_small_m_int8_formats_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    for dt in [
        DType::Q4K,
        DType::Q5K,
        DType::Mxfp4,
        DType::Q6K,
        DType::Q8_0,
        DType::Q4_0,
        DType::Iq4Nl,
    ] {
        moe_quant_resident_parity(&vk, dt, 4);
    }
}

/// Batched (`rows = 16`, past `moe.small_m = 8` with partial tiles `< BM_TILE` per expert)
/// resident `Op::MoeFfn` parity across all 11 `EXPERT_GRID` `mmq` formats that gained `live`
/// row masking (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q5_K`, `Q2_0`, `Q2_K`, `Q3_K`, `MXFP4`,
/// `NVFP4`).
#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "requires a Vulkan GPU"]
fn moe_batched_live_mask_formats_parity() {
    let Some(vk) = gpu() else {
        return;
    };
    for dt in [
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q5K,
        DType::Q2_0,
        DType::Q2K,
        DType::Q3K,
        DType::Mxfp4,
        DType::Nvfp4,
    ] {
        moe_quant_resident_parity(&vk, dt, 16);
    }
}
