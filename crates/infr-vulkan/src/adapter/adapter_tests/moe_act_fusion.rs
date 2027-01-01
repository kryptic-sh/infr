//! The batched MoE arms' fused activation and Q8 quantization.

use super::quant_blocks::{deq_q8, q4k, q8_0};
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

/// The shape of the paged batched int8 `Op::MoeFfn` fixture below: Q8_0 router/gate/up/down over
/// [`PAGED_N_EXPERTS`] experts (top-[`PAGED_TOP_K`], split SiLU), [`PAGED_ROWS`] rows ×
/// [`PAGED_NE`] wide.
const PAGED_ROWS: usize = 16;
const PAGED_NE: usize = 256;
const PAGED_NFF: usize = 256;
const PAGED_N_EXPERTS: usize = 4;
const PAGED_TOP_K: usize = 2;

/// The paged batched int8 `Op::MoeFfn` the quantize-hoist tests share: Q8_0 router/gate/up/down
/// over 4 experts (top-2, split SiLU), 16 rows × `ne = 256`, run over a fully-resident pager
/// arena. Returns the GPU output, the host reference (the same Q8_0 banks dequantized, the
/// activations round-tripped through the same per-32-block symmetric Q8 quantizer the paged arm
/// applies through `quant_q8`/`gather_rows` and its fused activation) and the execute's captured
/// dispatch grids.
fn paged_batched_q8_ffn(be_: &VulkanBackend) -> (Vec<f32>, Vec<f32>, crate::recorder::TestGrids) {
    use crate::pager::{
        ExpertBytes, ExpertSource, MoePagerLayout, MoePoolSpec, Role, buffer_identity,
    };
    use std::sync::Arc;

    let (ne, n_expert, n_used, nff, rows) = (
        PAGED_NE,
        PAGED_N_EXPERTS,
        PAGED_TOP_K,
        PAGED_NFF,
        PAGED_ROWS,
    );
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
    let (rd, gd, ud, dd) = (deq_q8(&rq), deq_q8(&gq), deq_q8(&uq), deq_q8(&dq));
    let x: Vec<f32> = (0..rows * ne).map(|i| f(i, 0.11) * 0.1 + 0.05).collect();

    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    let silu = |z: f32| z / (1.0 + (-z).exp());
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
        // The paged batched arm reads int8-quantized activations (`quant_q8` + `gather_rows` for
        // gate/up, the fused activation's Q8 for the down input) — round-trip both.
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
            let w_e = probs[e] / wsum;
            for i in 0..ne {
                want[t * ne + i] += w_e * dot(&dd[ds + i * nff..ds + (i + 1) * nff], &actvq);
            }
        }
    }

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
    let ((), grids) =
        crate::recorder::capture_test_grids(|| be_.execute(plan.as_ref(), &bind).unwrap());
    let mut got = vec![0f32; rows * ne];
    be_.download(yb.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    (got, want, grids)
}

/// The paged batched arm (`paged_batched_ffn`) fuses the activation's Q8 output quantization the
/// same way: with a plain down bank and split SiLU, it builds `silu_mul_q8` and not `silu_mul`,
/// and the gate/up input runs the hoisted `quant_q8` + `gather_rows` rather than the fused
/// `quant_q8_gather`.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_batched_ffn_fuses_act_q8() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(&"paged_batched_ffn_fuses_act_q8: no int8 dot here");
        return;
    }
    let (got, _want, _grids) = paged_batched_q8_ffn(&be_);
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
        built.contains(&"quant_q8"),
        "paged batched MoE did not build the hoisted quant_q8: {built:?}"
    );
    assert!(
        built.contains(&"gather_rows"),
        "paged batched MoE did not build the hoisted gather_rows: {built:?}"
    );
    assert!(
        !built.contains(&"quant_q8_gather"),
        "paged batched MoE still built the fused quant_q8_gather: {built:?}"
    );
}

/// The paged batched int8 arm hoists the gate/up Q8 quantize the way the resident batched arm
/// does: one `quant_q8` over the `rows` input rows, then `gather_rows` copies of the codes and
/// scales into the packed slot layout by `bucket_rows`, and no fused `quant_q8_gather` dispatch.
/// The output matches a host reference that dequantizes the same Q8_0 banks and round-trips the
/// activations through the same per-32-block quantizer.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn paged_batched_ffn_hoists_q8_quantize_and_matches_host() {
    let Some(be_) = infr_testkit::gpu_or_skip_noted(VulkanBackend::new()) else {
        return; // no GPU — self-skip
    };
    if !be_.caps().i8_dot {
        infr_testkit::note_skip(
            &"paged_batched_ffn_hoists_q8_quantize_and_matches_host: no int8 dot here",
        );
        return;
    }
    let (got, want, grids) = paged_batched_q8_ffn(&be_);
    let count = |name: &str| grids.iter().filter(|(n, _)| *n == name).count();
    assert_eq!(
        count("quant_q8_gather") + count("quant_q8_gather_hi"),
        0,
        "the paged batched int8 route still runs the fused gather-quantize: {grids:?}"
    );
    // `quant_q8`'s grid covers the `rows` input rows' 32-element blocks in
    // `QUANT_Q8_BLOCKS_PER_WG`-block workgroups — pinned, not just its count, so a regression to
    // `m = n_pairs` (twice the blocks) or a second quantizer fails here.
    let quants: Vec<(&str, [u32; 3])> = grids
        .iter()
        .copied()
        .filter(|(n, _)| n.starts_with("quant_q8"))
        .collect();
    assert_eq!(
        quants.len(),
        1,
        "the paged batched int8 route must run one quantize dispatch: {grids:?}"
    );
    assert_eq!(
        quants[0].0, "quant_q8",
        "the paged batched int8 route's one quantize is not the plain row quantizer: {grids:?}"
    );
    let sg = crate::recorder::Recorder::native_sg_of(&be_).max(32);
    let limits = be_.kernel_limits();
    let max_wg = limits.workgroup_invocations.min(limits.workgroup_size[0]);
    let target_wg = 32 * crate::recorder::QUANT_Q8_BLOCKS_PER_WG as u32;
    let mut warps = (target_wg.min(max_wg) / sg).max(1);
    if limits.workgroup_subgroups > 0 {
        warps = warps.min(limits.workgroup_subgroups);
    }
    let blocks_per_wg = sg * warps / 32;
    let want_grid = ((PAGED_ROWS * (PAGED_NE / 32)) as u32).div_ceil(blocks_per_wg);
    assert_eq!(
        quants[0].1,
        [want_grid, 1, 1],
        "the quantize grid must cover `rows` = {PAGED_ROWS} input rows, not the packed slots: \
         {grids:?}"
    );
    assert_eq!(
        count("gather_rows"),
        3,
        "the paged batched int8 route must gather the codes, scales and code sums: {grids:?}"
    );
    // 32 packed slots (16 rows × top-2) of ne=256: `qa` 64 words a row → 2048 words in 64-word
    // workgroups = 32; `qda`/`qsa` 4 words a row → 128 words = 2.
    let mut gathers: Vec<u32> = grids
        .iter()
        .filter(|(n, _)| *n == "gather_rows")
        .map(|(_, g)| g[0])
        .collect();
    gathers.sort_unstable();
    assert_eq!(
        gathers,
        vec![2, 2, 32],
        "the gather grids must cover the packed codes/scales scratch: {grids:?}"
    );
    let built = be_.built_kernel_names();
    assert!(
        built.contains(&"quant_q8"),
        "paged batched MoE did not build the hoisted quant_q8: {built:?}"
    );
    assert!(
        !built.contains(&"quant_q8_gather"),
        "paged batched MoE still built the fused quant_q8_gather: {built:?}"
    );
    assert!(
        got.iter().all(|v| v.is_finite()),
        "paged batched moe_ffn produced a non-finite output"
    );
    assert!(
        got.iter().any(|&v| v != 0.0),
        "paged batched moe_ffn output is all zero"
    );
    // The reference's own scale is ~1e-2, so bound the error relative to it: an absolute 2e-2
    // bound passes a zeroed output or a wrong gather row/stride; the measured max error here is
    // 4.9e-4 of `want_max` (2027-01-02, RX 7900 XTX RADV).
    let want_max = want.iter().fold(0f32, |m, &v| m.max(v.abs()));
    assert!(want_max > 0.0, "host reference is all zero");
    let max_err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    let err_rms = rms(&got
        .iter()
        .zip(&want)
        .map(|(g, w)| g - w)
        .collect::<Vec<_>>());
    let want_rms = rms(&want);
    assert!(
        max_err <= 1e-2 * want_max,
        "paged batched moe_ffn max error {max_err:e} exceeds 1e-2 × reference max {want_max:e}"
    );
    assert!(
        err_rms <= 1e-3 * want_rms,
        "paged batched moe_ffn rms error {err_rms:e} exceeds 1e-3 × reference rms {want_rms:e}"
    );
}
