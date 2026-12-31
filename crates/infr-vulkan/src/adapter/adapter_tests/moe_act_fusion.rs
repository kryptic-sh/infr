//! The batched MoE arms' fused activation and Q8 quantization.

use super::quant_blocks::{q4k, q8_0};
use super::*;

/// The batched MoE arms fuse the activation's Q8 quantization (`silu_mul_q8` /
/// `silu_mul_fused_q8` / `gelu_mul_fused_q8`) whenever the down-projection takes plain Q8. Run
/// each activation shape twice on the same tree — `quant_q8.experts_hi` on takes the two-step
/// `ae` + `quant_q8_hi` path (Q4_K down has an outlier build), off the fused path — with
/// gate/up rows within an expert all the same vector so every 32-element activation block is
/// constant and no block splits (the plain and outlier quantizers then write identical
/// `qa`/`dact`/`sact` bits). Require bit-identical output, and that the fused kernel is built
/// only on the fused backend while the two-step reference runs the gate/up row quantize plus a
/// separate down quantize (`quant_q8_hi`; the fused path runs only the one hoisted gate/up
/// `quant_q8`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit() {
    let backend = |hi: bool| {
        let mut cfg = crate::test_config();
        // Keep batched Q4_K down on `matmul_mmq_experts_with` so `quant_q8.experts_hi` runs.
        cfg.kernels.vulkan.tune.pin("moe.coopmat_experts", "false");
        cfg.kernels
            .vulkan
            .tune
            .entries
            .push(infr_core::config::TuneEntry {
                key: "quant_q8.experts_hi".into(),
                value: hi.to_string(),
                level: infr_core::config::TuneLevel::Cli,
            });
        infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
    };
    let Some(be_on) = backend(true) else {
        return; // no GPU — self-skip
    };
    if !be_on.caps().i8_dot {
        infr_testkit::note_skip(
            &"moe_ffn_batched_fused_act_q8_matches_outlier_reference_bit_for_bit: no int8 dot \
             here",
        );
        return;
    }
    let be_off = backend(false).expect("the GPU found above");
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
    // Distinct per-expert router rows so top-k selection is unambiguous.
    let router: Vec<f32> = (0..n_expert * ne)
        .map(|i| f(i, 0.037) + (i / ne) as f32 * 0.15)
        .collect();
    // A stacked [n_expert, n_rows, ne] bank whose rows within an expert are identical: the
    // activation output is then constant over each 32-element block and cannot trip the
    // outlier split (`amax > 16 * next`).
    let uniform_bank = |n_rows: usize, seed: f32| -> Vec<f32> {
        let mut bank = Vec::with_capacity(n_expert * n_rows * ne);
        for e in 0..n_expert {
            let row: Vec<f32> = (0..ne)
                .map(|k| f(k + e * ne, seed) * 0.3 + 0.02 * (e as f32 + 1.0))
                .collect();
            for _ in 0..n_rows {
                bank.extend_from_slice(&row);
            }
        }
        bank
    };
    let split_gate = uniform_bank(nff, 0.017);
    let split_up = uniform_bank(nff, 0.023);
    let mut fused_gu = Vec::with_capacity(n_expert * 2 * nff * ne);
    for e in 0..n_expert {
        fused_gu.extend_from_slice(&split_gate[e * nff * ne..(e + 1) * nff * ne]);
        fused_gu.extend_from_slice(&split_up[e * nff * ne..(e + 1) * nff * ne]);
    }
    let down: Vec<f32> = (0..n_expert * ne * nff)
        .map(|i| f(i, 0.029) * 0.3)
        .collect();
    let (rq, split_gq, split_uq, fused_guq, dq) = (
        q8_0(&router),
        q8_0(&split_gate),
        q8_0(&split_up),
        q8_0(&fused_gu),
        q4k(&down),
    );
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();
    let clamp = Some(infr_core::graph::SwigluClamp::PreAct(1.5f32));
    /// The run's output bits, the kernels it built, and the execute's captured dispatch grids
    /// (`recorder::capture_test_grids`), which count the quantize dispatches per forward.
    type RunResult = (Vec<u32>, Vec<&'static str>, crate::recorder::TestGrids);

    let run = |be_: &VulkanBackend, fused: bool, act: Activation| -> RunResult {
        let mut g = Graph::new();
        let xi = g.input(TensorDesc::new(vec![rows, ne], DType::F32));
        let ri = g.weight(TensorDesc::new(vec![n_expert, ne], DType::Q8_0));
        let gu_width = if fused { 2 * nff } else { nff };
        let gi = g.weight(TensorDesc::new(vec![n_expert, gu_width, ne], DType::Q8_0));
        let ui = if fused {
            gi
        } else {
            g.weight(TensorDesc::new(vec![n_expert, nff, ne], DType::Q8_0))
        };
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
            fused_gate_up: fused,
            dst: yi,
            ne: ne as u32,
            n_expert: n_expert as u32,
            n_used: n_used as u32,
            n_ff_exp: nff as u32,
            scale: 1.0,
            act,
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
            swiglu_clamp: clamp,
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
        let gb = mk(
            if fused { &fused_guq } else { &split_gq },
            BufferUsage::Weights,
        );
        let db = mk(&dq, BufferUsage::Weights);
        let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
        let plan = be_.compile(&g).unwrap();
        let mut bind = Bindings::new();
        bind.bind(xi, xb.as_ref());
        bind.bind(ri, rb.as_ref());
        bind.bind(gi, gb.as_ref());
        let ub = if fused {
            None
        } else {
            Some(mk(&split_uq, BufferUsage::Weights))
        };
        if let Some(ub) = &ub {
            bind.bind(ui, ub.as_ref());
        }
        bind.bind(di, db.as_ref());
        bind.bind(yi, yb.as_ref());
        // Capture the execute's own dispatches: the fused path must quantize only the gate/up
        // input rows (one `quant_q8`), the two-step reference the down input as well.
        let ((), grids) =
            crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &bind).unwrap());
        let mut got = vec![0f32; rows * ne];
        be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        assert!(got.iter().all(|v| v.is_finite()));
        assert!(got.iter().any(|&v| v != 0.0));
        (
            got.iter().map(|v| v.to_bits()).collect(),
            be_.built_kernel_names(),
            grids,
        )
    };

    for (act, fused, expect) in [
        (Activation::Silu, false, "silu_mul_q8"),
        (Activation::Silu, true, "silu_mul_fused_q8"),
        (Activation::Gelu, true, "gelu_mul_fused_q8"),
    ] {
        let (on_bits, k_on, g_on) = run(&be_on, fused, act);
        let (off_bits, k_off, g_off) = run(&be_off, fused, act);
        assert!(
            k_off.contains(&expect),
            "{expect}: fused path (hi off) did not build {expect}: {k_off:?}"
        );
        let quant = |grids: &[(&str, [u32; 3])], k: &str| {
            grids.iter().filter(|(name, _)| *name == k).count()
        };
        let quant_dispatches = |grids: &[(&str, [u32; 3])]| {
            grids
                .iter()
                .filter(|(name, _)| name.starts_with("quant_q8"))
                .count()
        };
        assert_eq!(
            quant_dispatches(&g_off),
            1,
            "{expect}: the fused path must run one quantize dispatch (the hoisted gate/up row \
             quantize), not a second one over the down input: {g_off:?}"
        );
        assert_eq!(
            quant(&g_off, "quant_q8"),
            1,
            "{expect}: the fused path's one quantize is the plain gate/up row quantizer: {g_off:?}"
        );
        assert_eq!(
            quant(&g_off, "quant_q8_hi"),
            0,
            "{expect}: the fused path (hi off) ran an outlier quantizer: {g_off:?}"
        );
        assert_eq!(
            quant_dispatches(&g_on),
            2,
            "{expect}: the two-step reference runs the gate/up row quantize and a separate down \
             input quantize: {g_on:?}"
        );
        assert_eq!(
            quant(&g_on, "quant_q8_hi"),
            1,
            "{expect}: the two-step reference's down quantize should take the outlier quantizer \
             (Q4_K down has an outlier build): {g_on:?}"
        );
        assert!(
            k_on.contains(&"quant_q8_hi"),
            "{expect}: two-step reference (hi on) did not build quant_q8_hi: {k_on:?}"
        );
        assert!(
            !k_on.contains(&expect),
            "{expect}: two-step reference built the fused kernel: {k_on:?}"
        );
        assert_eq!(
            off_bits, on_bits,
            "{expect}: fused activation+Q8 output bits differ from the two-step quantize reference"
        );
    }
}

/// The paged batched arm (`paged_batched_ffn`) fuses the activation's Q8 output quantization the
/// same way: with a plain down bank and split SiLU, it builds `silu_mul_q8` and not `silu_mul`,
/// and skips the separate `quant_q8` over `ae` (the gate/up input still runs the fused
/// `quant_q8_gather`).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_batched_ffn_fuses_act_q8() {
    use crate::pager::{
        ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
    };
    use std::sync::Arc;

    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(&"paged_batched_ffn_fuses_act_q8: no int8 dot here");
        return;
    }
    let (ne, n_expert, n_used, nff, rows) = (256usize, 4usize, 2usize, 256usize, 16usize);
    let f = |i: usize, s: f32| (i as f32 * s).sin() * 0.5;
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
    let (rq, gq, uq, dq) = (q8_0(&router), q8_0(&gate), q8_0(&up), q8_0(&down));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();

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
    let plan = be_.compile(&g).unwrap();

    let spec = |role: Role, bytes: usize| MoePoolSpec {
        role,
        slot_bytes: bytes / n_expert,
        n_slots: n_expert,
        host: None,
    };
    be_.init_moe_pager(MoePagerLayout {
        n_blocks: n_expert,
        pools: vec![
            spec(Role::Gate, gq.len()),
            spec(Role::Up, uq.len()),
            spec(Role::Down, dq.len()),
        ],
        ring_bytes: 0,
    })
    .unwrap();
    let mut binds: Vec<(TensorId, Box<dyn Buffer>)> = Vec::with_capacity(3);
    for (role, tid, bank) in [
        (Role::Gate, gi, gq.as_slice()),
        (Role::Up, ui, uq.as_slice()),
        (Role::Down, di, dq.as_slice()),
    ] {
        let placeholder = be_.alloc_uninit(4, BufferUsage::Weights).unwrap();
        be_.register_paged_expert(
            role,
            buffer_identity(placeholder.as_ref()),
            ExpertSource {
                bytes: ExpertBytes::Mmap(Arc::new(bank.to_vec())),
                stride_bytes: bank.len() / n_expert,
                layer_base: 0,
            },
            n_expert,
        )
        .unwrap();
        binds.push((tid, placeholder));
    }
    let mk = |bytes: &[u8], usage| {
        let b = be_.alloc(bytes.len(), usage).unwrap();
        be_.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let xb = mk(bytemuck::cast_slice(&x), BufferUsage::Activations);
    let rb = mk(&rq, BufferUsage::Weights);
    let yb = be_.alloc(rows * ne * 4, BufferUsage::Activations).unwrap();
    let mut bind = Bindings::new();
    bind.bind(xi, xb.as_ref());
    bind.bind(ri, rb.as_ref());
    for (tid, placeholder) in &binds {
        bind.bind(*tid, placeholder.as_ref());
    }
    bind.bind(yi, yb.as_ref());
    be_.execute(plan.as_ref(), &bind).unwrap();
    let mut got = vec![0f32; rows * ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    assert!(got.iter().all(|v| v.is_finite()));
    assert!(got.iter().any(|&v| v != 0.0));

    let built = be_.built_kernel_names();
    assert!(
        built.contains(&"silu_mul_q8"),
        "paged batched MoE did not build silu_mul_q8: {built:?}"
    );
    assert!(
        !built.contains(&"silu_mul"),
        "fused paged batched MoE still built silu_mul: {built:?}"
    );
    assert!(
        !built
            .iter()
            .any(|k| *k == "quant_q8" || *k == "quant_q8_hi"),
        "fused paged batched MoE still built the separate down quantizer: {built:?}"
    );
    assert!(
        built.contains(&"quant_q8_gather"),
        "paged batched MoE did not build quant_q8_gather: {built:?}"
    );
}
